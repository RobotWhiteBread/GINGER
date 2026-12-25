# FILE: GINGER_pipeline.R (Self-Documenting R Version)

# --- 1. SETUP: LOAD LIBRARIES ---
# Scientific: Load required packages. This block checks if a package is installed,
#             and if not, installs it before loading. The deep learning packages
#             (torch, torchvision, magick) are only loaded when a stage needs them,
#             so the analysis stage can run on a machine without torch.
# Layman's:  Getting all the specialized tools we need from our R toolbox. If a
#            tool is missing, the script will grab it from the internet first.
core_packages <- c(
  "magrittr", "yaml", "logger", "argparse", "dplyr", "readr", "tidyr", "ggplot2",
  "MASS", "umap", "Rtsne", "dbscan", "mclust", "cluster", "randomForest",
  "plotly", "htmlwidgets"
)
deep_learning_packages <- c("torch", "torchvision", "magick", "rsample")

load_packages <- function(packages) {
  for (pkg in packages) {
    if (!suppressPackageStartupMessages(require(pkg, character.only = TRUE))) {
      install.packages(pkg, dependencies = TRUE, repos = "https://cloud.r-project.org")
      suppressPackageStartupMessages(library(pkg, character.only = TRUE))
    }
  }
}

load_deep_learning_packages <- function() {
  load_packages(deep_learning_packages)
  if (!torch::torch_is_installed()) {
    torch::install_torch()
  }
}

load_packages(core_packages)

# --- PROFESSIONAL LOGGING SETUP ---
# Scientific: Configures a logger to output timestamped messages.
# Layman's:  Sets up a detailed diary for the script to write down what it's doing.
log_info("GINGER Pipeline (R Version) Initialized")


# --- HELPER FUNCTIONS ---
load_config <- function(path) {
  if (!file.exists(path)) {
    stop("Configuration file not found at '", path, "'. Copy config.example.yaml to config.yaml and edit it.")
  }
  log_info("Loading configuration from: {path}")
  yaml::read_yaml(path)
}

find_image_files <- function(root_dir, exclude_dirs, exclude_files) {
  # --- DISCOVER IMAGE FILES ---
  # Scientific: Lists all image files under the root directory, filtering against
  #             the exclusion lists. The parent folder name is the class label.
  # Layman's:  Searches through all the folders to find every valid picture,
  #            ignoring any files or folders we've told it to skip.
  log_info("Discovering image files...")
  if (!dir.exists(root_dir)) {
    stop("image_data_root '", root_dir, "' is not a folder. Update it in your config file.")
  }
  all_files <- normalizePath(list.files(root_dir, recursive = TRUE, full.names = TRUE), winslash = "/")
  image_files <- all_files[grepl("\\.(png|jpg|jpeg)$", all_files, ignore.case = TRUE)]
  for (ex_dir in unlist(exclude_dirs)) {
    ex_dir <- normalizePath(ex_dir, winslash = "/", mustWork = FALSE)
    image_files <- image_files[!startsWith(image_files, ex_dir)]
  }
  image_files <- image_files[!(tolower(basename(image_files)) %in% tolower(unlist(exclude_files)))]
  files_df <- tibble(filepath = image_files, class_name = basename(dirname(image_files)))
  log_info("Found {nrow(files_df)} images across {n_distinct(files_df$class_name)} classes.")
  files_df
}

# Scientific: Deterministic preprocessing shared by training, validation and
#             feature extraction: decode to a float tensor, resize to 224 x 224,
#             and normalise with the ImageNet channel means and standard deviations.
# Layman's:  Opens a picture, shrinks it to the size the model expects, and puts
#            its colours on the scale the model was originally taught with.
load_image_tensor <- function(path) {
  magick::image_read(path) %>%
    transform_to_tensor() %>%
    transform_resize(size = c(224, 224))
}

normalize_image <- function(x) {
  transform_normalize(x, mean = c(0.485, 0.456, 0.406), std = c(0.229, 0.224, 0.225))
}

# Scientific: Random augmentation for training images only.
# Layman's:  Randomly flips, rotates and brightens training pictures so the
#            computer learns the leaf, not the way the photo happened to be taken.
augment_image <- function(x) {
  x %>%
    transform_random_horizontal_flip() %>%
    transform_random_rotation(degrees = 20) %>%
    transform_color_jitter(brightness = 0.2)
}

make_image_dataset <- function(df, class_levels, augment = FALSE) {
  # --- TORCH IMAGE DATASET ---
  # Scientific: A torch dataset that loads an image from a path and returns the
  #             image tensor, its integer class label (1-based) and the path.
  # Layman's:  A recipe book that tells torch how to find an image, open it and
  #            prepare it for the model.
  image_dataset <- dataset(
    name = "ImageDataset",
    initialize = function(df, class_levels, augment) {
      self$paths <- df$filepath
      self$labels <- match(df$class_name, class_levels)
      self$augment <- augment
    },
    .getitem = function(i) {
      path <- self$paths[i]
      x <- tryCatch(load_image_tensor(path), error = function(e) {
        stop("Could not read image '", path, "': ", conditionMessage(e),
             "\nRemove the file or add its name to exclude_files in your config.", call. = FALSE)
      })
      if (self$augment) x <- augment_image(x)
      list(x = normalize_image(x), y = self$labels[i], path = path)
    },
    .length = function() {
      length(self$paths)
    }
  )
  image_dataset(df, class_levels, augment)
}

build_model <- function(architecture, num_classes, pretrained) {
  # Scientific: Instantiates a torchvision ResNet and replaces its final fully
  #             connected layer with one sized for the target classes.
  # Layman's:  Gets the "vision brain" and swaps its last layer for one that
  #            knows how many species we have.
  constructor <- paste0("model_", architecture)
  if (!exists(constructor, where = asNamespace("torchvision")) || !grepl("^resnet", architecture)) {
    stop("model_architecture '", architecture, "' is not supported. Use a ResNet such as resnet18, resnet34 or resnet50.")
  }
  net <- get(constructor, envir = asNamespace("torchvision"))(pretrained = pretrained)
  net$fc <- nn_linear(net$fc$in_features, num_classes)
  net
}

# --- STAGE 1: MODEL TRAINING ---
run_training <- function(config, files_df) {
  # Scientific: Trains a Convolutional Neural Network on labelled images,
  #             minimising cross-entropy loss, and saves the model with the
  #             highest validation accuracy.
  # Layman's:  Teaches the computer to recognise the species by showing it
  #            labelled examples, and keeps the "smartest" version of its brain.
  log_info("--- STAGE 1: MODEL TRAINING ---")
  device <- if (cuda_is_available()) "cuda" else "cpu"
  model_path <- file.path(config$output_dir, paste0(config$project_name, "_best_model.pt"))
  class_levels <- sort(unique(files_df$class_name))
  pretrained <- if (is.null(config$training$pretrained)) TRUE else isTRUE(config$training$pretrained)

  split <- rsample::initial_split(files_df, prop = 0.8, strata = class_name)
  train_ds <- make_image_dataset(rsample::training(split), class_levels, augment = TRUE)
  val_ds <- make_image_dataset(rsample::testing(split), class_levels)

  train_dl <- dataloader(train_ds, batch_size = config$training$batch_size, shuffle = TRUE)
  val_dl <- dataloader(val_ds, batch_size = config$training$batch_size)

  net <- build_model(config$training$model_architecture, length(class_levels), pretrained)
  net$to(device = device)

  optimizer <- optim_adam(net$parameters, lr = config$training$learning_rate)
  criterion <- nn_cross_entropy_loss()

  best_acc <- -1
  for (epoch in seq_len(config$training$epochs)) {
    net$train()
    coro::loop(for (batch in train_dl) {
      optimizer$zero_grad()
      output <- net(batch$x$to(device = device))
      loss <- criterion(output, batch$y$to(device = device))
      loss$backward()
      optimizer$step()
    })

    net$eval()
    correct <- 0
    total <- 0
    with_no_grad({
      coro::loop(for (batch in val_dl) {
        output <- net(batch$x$to(device = device))
        preds <- output$argmax(dim = 2)
        total <- total + batch$y$size(1)
        correct <- correct + (preds == batch$y$to(device = device))$sum()$item()
      })
    })

    val_acc <- correct / total
    log_info("Epoch {epoch}/{config$training$epochs} | Validation Accuracy: {sprintf('%.4f', val_acc)}")
    if (val_acc > best_acc) {
      best_acc <- val_acc
      torch_save(net, model_path)
      log_info("  -> New best model saved with accuracy: {sprintf('%.4f', best_acc)}")
    }
  }
  log_info("Training complete. Best model saved to {model_path}")
  model_path
}

# --- STAGE 2: FEATURE EXTRACTION ---
run_feature_extraction <- function(config, model_path, files_df) {
  # Scientific: Loads the trained model, removes the final classification layer
  #             and captures the penultimate-layer output for every image.
  # Layman's:  Asks the trained brain what it thinks of each image, but stops it
  #            before it names a species. The result is a "digital fingerprint".
  log_info("--- STAGE 2: FEATURE EXTRACTION ---")
  device <- if (cuda_is_available()) "cuda" else "cpu"
  output_csv_path <- file.path(config$output_dir, config$feature_extraction$output_csv_name)

  net <- torch_load(model_path)
  net$fc <- nn_identity()
  net$to(device = device)
  net$eval()

  ds <- make_image_dataset(files_df, sort(unique(files_df$class_name)))
  dl <- dataloader(ds, batch_size = config$training$batch_size)

  all_features <- list()
  all_paths <- c()
  with_no_grad({
    coro::loop(for (batch in dl) {
      feats <- net(batch$x$to(device = device))
      all_features[[length(all_features) + 1]] <- as.array(feats$cpu())
      all_paths <- c(all_paths, unlist(batch$path))
    })
  })

  features_mat <- do.call(rbind, all_features)
  colnames(features_mat) <- paste0("deep_feat_", seq_len(ncol(features_mat)) - 1)

  features_df <- as_tibble(features_mat) %>%
    mutate(filepath = all_paths, class_name = basename(dirname(all_paths)))

  write_csv(features_df, output_csv_path)
  log_info("Feature extraction complete. Data saved to {output_csv_path}")
  features_df
}

# --- STAGE 3: VISUALIZATION & ANALYSIS ---
run_visualization <- function(config, features_df) {
  log_info("--- STAGE 3: VISUALIZATION & ANALYSIS ---")
  output_dir <- config$output_dir
  out_file <- function(suffix) file.path(output_dir, paste0(config$project_name, suffix))
  seed <- if (is.null(config$seed)) 42 else config$seed
  set.seed(seed)

  # --- 1. Prepare Data ---
  # Scientific: Standardises each deep feature to zero mean and unit variance.
  #             Features that are constant across all images carry no
  #             information and are dropped.
  # Layman's:  Puts all the numbers in the "digital fingerprints" on the same
  #            scale so that no single number unfairly dominates the analysis.
  log_info("Preparing data for analysis...")
  X <- as.matrix(features_df[, grepl("^deep_feat_", names(features_df))])
  X <- X[, apply(X, 2, sd) > 0, drop = FALSE]
  X_scaled <- scale(X)
  y <- factor(features_df$class_name)
  n_samples <- nrow(X_scaled)
  n_classes <- nlevels(y)
  if (n_classes < 2) stop("The analysis stage needs images from at least two classes (species folders).")
  results <- tibble(filepath = features_df$filepath, class_name = features_df$class_name)

  # --- 2. Dimensionality Reduction ---
  # Scientific: Projects the high-dimensional features to 2 or 3 dimensions with
  #             PCA, LDA, t-SNE and UMAP. LDA, the Gaussian mixture and the
  #             MANOVA are computed on leading principal components, because
  #             they need fewer variables than samples.
  # Layman's:  Turns each long "fingerprint" into a point on a simple map where
  #            similar images sit close together.
  log_info("Performing dimensionality reduction...")
  pca <- prcomp(X_scaled)
  n_pcs <- max(3, min(20, ncol(pca$x), n_samples - n_classes - 1))
  pcs <- pca$x[, seq_len(n_pcs), drop = FALSE]
  results <- results %>% mutate(PC1 = pcs[, 1], PC2 = pcs[, 2], PC3 = pcs[, 3])

  lda_scores <- predict(MASS::lda(pcs, grouping = y))$x
  results$LDA1 <- lda_scores[, 1]
  if (ncol(lda_scores) >= 2) results$LDA2 <- lda_scores[, 2]

  tsne <- Rtsne::Rtsne(X_scaled, dims = 2, perplexity = min(30, max(1, (n_samples - 1) %/% 3)),
                       check_duplicates = FALSE)
  results <- results %>% mutate(TSNE1 = tsne$Y[, 1], TSNE2 = tsne$Y[, 2])

  umap_config <- umap::umap.defaults
  for (name in names(config$visualization$umap)) umap_config[[name]] <- config$visualization$umap[[name]]
  umap_scores <- umap::umap(X_scaled, config = umap_config)$layout
  results <- results %>% mutate(UMAP1 = umap_scores[, 1], UMAP2 = umap_scores[, 2])

  # --- 3. Statistical Analysis ---
  # Scientific: MANOVA tests whether the class means differ on the first three
  #             principal components.
  # Layman's:  A statistical test of whether the species groups are distinct, or
  #            whether the differences could be due to chance.
  log_info("Performing MANOVA statistical test...")
  manova_fit <- manova(cbind(PC1, PC2, PC3) ~ class_name, data = results)
  capture.output(summary(manova_fit, test = "Wilks"), file = out_file("_manova_results.txt"))

  # --- 4. Plotting ---
  log_info("Generating core visualizations...")
  save_scatter <- function(x_ax, y_ax, title, suffix) {
    p <- ggplot(results, aes(x = .data[[x_ax]], y = .data[[y_ax]], colour = class_name)) +
      geom_point(size = 2.5) + labs(title = title, colour = "Class") + theme_minimal()
    ggsave(out_file(suffix), p, width = 12, height = 8, dpi = 100, bg = "white")
  }
  save_scatter("PC1", "PC2", "PCA Plot", "_PCA_2D.png")
  save_scatter("LDA1", if ("LDA2" %in% names(results)) "LDA2" else "class_name", "LDA Plot", "_LDA_2D.png")
  save_scatter("UMAP1", "UMAP2", "UMAP Plot", "_UMAP_2D.png")

  fig <- plotly::plot_ly(results, x = ~PC1, y = ~PC2, z = ~PC3, color = ~class_name,
                         type = "scatter3d", mode = "markers", marker = list(size = 3))
  htmlwidgets::saveWidget(fig, out_file("_pca_3D_interactive.html"), selfcontained = FALSE)

  # --- 5. Clustering and Outlier Analysis ---
  # Scientific: KMeans and HDBSCAN find groupings without using the labels; the
  #             Local Outlier Factor flags the most anomalous images.
  # Layman's:  Lets the computer find natural "clumps" without looking at the
  #            labels, and flags images that are the "odd one out".
  log_info("Performing clustering and outlier detection...")
  kmeans_fit <- kmeans(X_scaled, centers = n_classes, nstart = 10)
  results$kmeans_cluster <- kmeans_fit$cluster
  silhouette <- mean(cluster::silhouette(kmeans_fit$cluster, dist(X_scaled))[, "sil_width"])
  log_info("KMeans Silhouette Score: {sprintf('%.3f', silhouette)}")
  log_info("KMeans vs. labels: Adjusted Rand Index {sprintf('%.3f', mclust::adjustedRandIndex(kmeans_fit$cluster, y))}")

  results$hdbscan_cluster <- dbscan::hdbscan(X_scaled, minPts = config$visualization$hdbscan$min_cluster_size)$cluster
  log_info("HDBSCAN found {n_distinct(results$hdbscan_cluster[results$hdbscan_cluster != 0])} clusters (0 = unclustered).")

  contamination <- config$visualization$outlier_detection$contamination
  lof_scores <- dbscan::lof(X_scaled, minPts = min(20, n_samples - 1))
  results$lof_outlier <- ifelse(lof_scores > quantile(lof_scores, 1 - contamination), -1, 1)
  log_info("Local Outlier Factor flagged {sum(results$lof_outlier == -1)} potential outliers.")

  p <- ggplot(results, aes(x = TSNE1, y = TSNE2, colour = class_name)) +
    geom_point(size = 2.5) +
    geom_point(data = results[results$lof_outlier == -1, ], shape = 4, size = 5, stroke = 1.5, colour = "red") +
    labs(title = "t-SNE with Outliers Highlighted (red crosses)", colour = "Class") + theme_minimal()
  ggsave(out_file("_tsne_with_outliers.png"), p, width = 12, height = 8, dpi = 100, bg = "white")

  # --- 6. Hybrid and Consistency Analysis ---
  # Scientific: A Gaussian mixture flags samples with ambiguous cluster
  #             membership (possible hybrids). Label consistency is the share
  #             of each sample's 5 nearest neighbours that carry its label.
  # Layman's:  Looks for plants that seem "in-between" two species, and checks
  #            whether each plant's closest look-alikes share its label.
  log_info("Running GMM for hybrid detection and checking neighbor consistency...")
  gmm <- tryCatch(mclust::Mclust(pcs, G = n_classes, verbose = FALSE), error = function(e) NULL)
  results$gmm_hybrid_candidate <- if (is.null(gmm)) FALSE else apply(gmm$z, 1, max) < 0.6
  log_info("Found {sum(results$gmm_hybrid_candidate)} potential hybrid candidates.")

  neighbors <- dbscan::kNN(X_scaled, k = min(5, n_samples - 1))$id
  results$nn_label_consistency <- rowMeans(matrix(y[neighbors] == y[row(neighbors)], nrow = n_samples))
  log_info("Found {sum(results$nn_label_consistency < 0.5)} samples with low neighbor consistency.")

  # --- 7. Feature Importance & Accuracy ---
  # Scientific: A Random Forest on the deep features gives a permutation-free
  #             importance ranking (mean decrease in Gini) and an out-of-bag
  #             accuracy, in which each image is scored only by trees that did
  #             not train on it. (The Python pipeline reports SHAP values here.)
  # Layman's:  Asks which parts of the "fingerprint" matter most for telling the
  #            species apart, and grades the computer only on images it has not seen.
  log_info("Calculating Random Forest feature importances...")
  rf <- randomForest::randomForest(x = X_scaled, y = y, ntree = 100)
  importance <- tibble(feature = rownames(rf$importance), importance = rf$importance[, "MeanDecreaseGini"]) %>%
    arrange(desc(importance)) %>% head(20)
  p <- ggplot(importance, aes(x = importance, y = reorder(feature, importance))) +
    geom_col() + labs(title = "Top 20 Deep Features (Random Forest importance)", x = "Mean decrease in Gini", y = NULL) +
    theme_minimal()
  ggsave(out_file("_feature_importance.png"), p, width = 10, height = 8, dpi = 100, bg = "white")
  log_info("Random Forest out-of-bag accuracy: {sprintf('%.3f', mean(rf$predicted == y))}")

  # --- 8. Final Reports ---
  log_info("Generating final summary reports...")
  counts <- as.data.frame(table(class_name = y, kmeans_cluster = factor(results$kmeans_cluster)))
  p <- ggplot(counts, aes(x = kmeans_cluster, y = class_name, fill = Freq)) +
    geom_tile() + geom_text(aes(label = Freq), colour = "white") +
    labs(title = "KMeans Cluster vs. True Label", x = "KMeans Cluster", y = "True Label") + theme_minimal()
  ggsave(out_file("_kmeans_confusion_matrix.png"), p, width = 10, height = 8, dpi = 100, bg = "white")

  results %>%
    dplyr::select(filepath, class_name, kmeans_cluster, hdbscan_cluster, lof_outlier,
                  nn_label_consistency, gmm_hybrid_candidate) %>%
    write_csv(out_file("_suspect_samples_for_review.csv"))

  log_info("--- Visualization and Analysis Complete ---")
}

# --- MAIN ORCHESTRATOR ---
main <- function(args) {
  # Scientific: Orchestrates the pipeline, calling the stages selected on the
  #             command line.
  # Layman's:  The "manager" that reads the settings and tells each worker when
  #            to start.
  config <- load_config(args$config)
  dir.create(config$output_dir, showWarnings = FALSE, recursive = TRUE)
  set.seed(if (is.null(config$seed)) 42 else config$seed)

  model_path <- file.path(config$output_dir, paste0(config$project_name, "_best_model.pt"))
  features_df <- NULL

  if (args$train || args$extract) {
    load_deep_learning_packages()
    torch_manual_seed(if (is.null(config$seed)) 42 else config$seed)
    files_df <- find_image_files(config$image_data_root, config$exclude_dirs, config$exclude_files)
  }

  if (args$train) {
    model_path <- run_training(config, files_df)
  }

  if (args$extract) {
    if (!file.exists(model_path)) stop("Model file not found. Please run training first.")
    features_df <- run_feature_extraction(config, model_path, files_df)
  }

  if (args$visualize) {
    if (is.null(features_df)) {
      features_path <- file.path(config$output_dir, config$feature_extraction$output_csv_name)
      if (!file.exists(features_path)) stop("Features file not found. Please run extraction first.")
      log_info("Loading features from {features_path} for visualization.")
      features_df <- readr::read_csv(features_path, show_col_types = FALSE)
    }
    run_visualization(config, features_df)
  }

  log_info("GINGER pipeline (R Version) has finished.")
}

# --- SCRIPT ENTRY POINT ---
if (!interactive()) {
  parser <- ArgumentParser(description = "GINGER: R Pipeline for Species Analysis")
  parser$add_argument("--config", default = "config.yaml", help = "Path to the YAML config file")
  parser$add_argument("--train", action = "store_true", help = "Run the training stage")
  parser$add_argument("--extract", action = "store_true", help = "Run feature extraction")
  parser$add_argument("--visualize", action = "store_true", help = "Run visualization")
  args <- parser$parse_args()
  if (!(args$train || args$extract || args$visualize)) {
    stop("Choose at least one stage to run: --train, --extract and/or --visualize.")
  }
  main(args)
}
