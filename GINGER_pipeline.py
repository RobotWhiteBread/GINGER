# FILE: GINGER_pipeline.py (Definitive, Self-Documenting & Corrected Version)

import os
import random
import yaml
import argparse
import logging
import matplotlib
matplotlib.use("Agg")  # Render plots to files; works on machines without a display.
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets
from PIL import Image
from tqdm import tqdm
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- OPTIONAL IMPORTS ---
# Scientific: Importing libraries for numerical operations, machine learning, and data visualization.
# Layman's:  Getting all the specialized tools we need from our toolbox to work with data and create charts.
try:
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.manifold import TSNE
    from sklearn.cluster import KMeans
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, cross_val_score
    from sklearn.metrics import classification_report, confusion_matrix, adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    from statsmodels.multivariate.manova import MANOVA
    from scipy.spatial import ConvexHull
    import plotly.express as px
    import plotly.graph_objects as go
    import umap
    import hdbscan
    import shap
except ImportError as e:
    logging.warning(f"A data analysis library is not installed: {e}. Visualization stage may be limited.")

# --- PROFESSIONAL LOGGING SETUP ---
# Scientific: Configures a logger to output timestamped messages with severity levels (INFO, WARNING, ERROR).
# Layman's:  Sets up a detailed diary for the script, so it can write down everything it does and when.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_config(path):
    # --- LOAD CONFIGURATION ---
    # Scientific: Parses a YAML file to load pipeline parameters into a Python dictionary.
    # Layman's:  Reads the main settings file (config.yaml) that tells the script what to do.
    logging.info(f"Loading configuration from: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def set_seed(seed):
    # --- FIX THE RANDOM SEED ---
    # Scientific: Seeds the Python, NumPy and PyTorch random number generators so that data splits, augmentation and weight initialisation repeat between runs.
    # Layman's:  Makes the "dice rolls" inside the script come out the same way every time, so two runs on the same data give the same answer.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def build_model(architecture, num_classes, pretrained):
    # --- BUILD THE NETWORK ---
    # Scientific: Instantiates a torchvision model and replaces its final fully connected layer with one sized for the target classes.
    # Layman's:  Gets the "vision brain" and swaps its last layer for one that knows how many species we have.
    model = models.get_model(architecture, weights='DEFAULT' if pretrained else None)
    if not hasattr(model, 'fc'):
        raise ValueError(
            f"model_architecture '{architecture}' has no 'fc' layer. GINGER supports the ResNet family "
            "(resnet18, resnet34, resnet50, ...) and other torchvision models that end in a layer named 'fc'."
        )
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# --- DATA HANDLING ---
def find_image_files(root_dir, exclude_dirs, exclude_files):
    # --- DISCOVER IMAGE FILES ---
    # Scientific: Traverses a directory tree to find all image files, filtering against exclusion lists. It maps class names (folder names) to integer labels.
    # Layman's:  Searches through all the folders to find every valid picture, ignoring any files or folders we've told it to skip.
    logging.info("Discovering image files...")
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"image_data_root '{root_dir}' is not a folder. Update it in your config file.")
    exclude_dirs = [os.path.normpath(p) for p in (exclude_dirs or [])]
    exclude_files = {name.lower() for name in (exclude_files or [])}
    samples, class_names = [], set()
    for dirpath, _, filenames in os.walk(root_dir):
        if any(os.path.normpath(dirpath).startswith(p) for p in exclude_dirs):
            continue
        for filename in filenames:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')) and filename.lower() not in exclude_files:
                class_name = os.path.basename(dirpath)
                class_names.add(class_name)
                samples.append((os.path.join(dirpath, filename), class_name))
    class_to_idx = {name: i for i, name in enumerate(sorted(list(class_names)))}
    samples_with_idx = [(path, class_to_idx[name]) for path, name in samples]
    logging.info(f"Found {len(samples)} images across {len(class_names)} classes.")
    return samples_with_idx, sorted(list(class_names))

class ImageDataset(torch.utils.data.Dataset):
    # --- PYTORCH IMAGE DATASET ---
    # Scientific: A custom PyTorch Dataset class that loads an image from a given path, applies transformations, and handles potential file loading errors.
    # Layman's:  A recipe book for the computer. It tells PyTorch how to find an image, open it, resize it for the model, and what to do if an image file is broken.
    def __init__(self, all_samples, transform=None):
        self.samples = all_samples
        self.transform = transform
        self.targets = [s[1] for s in all_samples]
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, target = self.samples[idx]
        try:
            image = datasets.folder.default_loader(path).convert("RGB")
            if self.transform: image = self.transform(image)
        except Exception as e:
            logging.error(f"Could not load image {path}: {e}")
            return torch.zeros(3, 224, 224), -1, path
        return image, target, path

# --- STAGE 1: MODEL TRAINING ---
def run_training(config, all_samples, class_names):
    # --- TRAIN THE NEURAL NETWORK ---
    # Scientific: Trains a Convolutional Neural Network (CNN) using labeled images. It minimizes cross-entropy loss via backpropagation and saves the model weights that achieve the highest validation accuracy.
    # Layman's:  Teaches the computer to recognize different ginger species by showing it thousands of labeled examples. It learns by guessing, getting corrected, and slowly getting smarter. We save the "smartest" version of its brain.
    logging.info("--- STAGE 1: MODEL TRAINING ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = config['output_dir']
    model_path = os.path.join(output_dir, f"{config['project_name']}_best_model.pth")
    num_workers = config['training'].get('num_workers', 2)
    
    # Scientific: Performs a stratified train/validation split to maintain class distribution in both sets, which is critical for unbiased evaluation.
    # Layman's:  Splits the data into a large "study pile" and a smaller "quiz pile," making sure both piles have the same mix of species.
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    targets = [target for _, target in all_samples]
    train_indices, val_indices = next(sss.split(all_samples, targets))

    # Scientific: Defines image augmentation and normalization pipelines for training and validation data.
    # Layman's:  Sets up rules to randomly flip, rotate, and tweak the colors of training images so the computer learns the important features, not just the specific orientation of a leaf.
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20), transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = ImageDataset([all_samples[i] for i in train_indices], transform=train_transform)
    val_dataset = ImageDataset([all_samples[i] for i in val_indices], transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=num_workers)

    # Scientific: Initializes a pre-trained ResNet18 model, replacing its final classification layer to match the number of target classes.
    # Layman's:  Gets a powerful, pre-trained "vision brain" (ResNet18) and attaches a new final layer customized for our specific ginger species.
    model = build_model(config['training']['model_architecture'], len(class_names), config['training'].get('pretrained', True))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    best_acc = -1.0  # Below any real accuracy, so the first epoch always saves a model.
    for epoch in range(config['training']['epochs']):
        model.train()
        for images, labels, _ in train_loader:
            valid_mask = (labels != -1)
            if not valid_mask.any(): continue
            images, labels = images[valid_mask].to(device), labels[valid_mask].to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels, _ in val_loader:
                valid_mask = (labels != -1)
                if not valid_mask.any(): continue
                images, labels = images[valid_mask].to(device), labels[valid_mask].to(device)
                outputs = model(images)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total if total > 0 else 0
        logging.info(f"Epoch {epoch+1}/{config['training']['epochs']} | Validation Accuracy: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_path)
            logging.info(f"  -> New best model saved with accuracy: {best_acc:.4f}")
            
    logging.info(f"Training complete. Best model saved to {model_path}")
    return model_path

# --- STAGE 2: FEATURE EXTRACTION ---
def run_feature_extraction(config, model_path, all_samples, class_names):
    # --- EXTRACT DEEP FEATURES ---
    # Scientific: Loads the trained model, removes the final classification layer, and performs a forward pass on all images. The output from the penultimate layer (a high-dimensional vector) is captured as the feature embedding.
    # Layman's:  Takes the "smartest brain" we saved, and for each image, asks "What do you think of this?" but stops it right before it gives a final name. The result is a list of numbers—a unique "digital fingerprint"—for each image.
    logging.info("--- STAGE 2: FEATURE EXTRACTION ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = config['output_dir']
    output_csv_path = os.path.join(output_dir, config['feature_extraction']['output_csv_name'])

    model = build_model(config['training']['model_architecture'], len(class_names), pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.fc = nn.Identity()
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset = ImageDataset(all_samples, transform=transform)
    loader = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config['training'].get('num_workers', 2))

    features, paths = [], []
    with torch.no_grad():
        for images, labels, path_batch in tqdm(loader, desc="Extracting Features"):
            valid_mask = (labels != -1)  # Unreadable images are marked -1 by ImageDataset and skipped.
            if not valid_mask.any(): continue
            images = images[valid_mask].to(device)
            feats = model(images)
            features.append(feats.cpu())
            paths.extend([p for i, p in enumerate(path_batch) if valid_mask[i]])

    if not features:
        raise RuntimeError("No images could be read, so there are no features to save.")
    features_tensor = torch.cat(features).numpy()
    df = pd.DataFrame(features_tensor, columns=[f'deep_feat_{i}' for i in range(features_tensor.shape[1])])
    df['filepath'] = paths
    df['class_name'] = [os.path.basename(os.path.dirname(p)) for p in paths]
    df.to_csv(output_csv_path, index=False)
    logging.info(f"Feature extraction complete. Data saved to {output_csv_path}")
    return df

# --- STAGE 3: VISUALIZATION & ANALYSIS ---
def run_visualization(config, features_df):
    logging.info("--- STAGE 3: VISUALIZATION & ANALYSIS (FULL SUITE) ---")
    output_dir = config['output_dir']
    project_name = config['project_name']
    
    # --- 1. Prepare Data ---
    # Scientific: Standardizes the high-dimensional feature data by scaling to zero mean and unit variance, a prerequisite for many ML algorithms.
    # Layman's:  Puts all the numbers in the "digital fingerprints" on the same scale (e.g., from -1 to 1) so that no single number unfairly dominates the analysis.
    logging.info("Preparing data for analysis...")
    seed = config.get('seed', 42)
    features_df = features_df.copy()
    features_df['image_name'] = features_df['filepath'].apply(os.path.basename)
    feature_columns = features_df.filter(regex='deep_feat_').columns
    X = features_df[feature_columns].values
    y = features_df['class_name'].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    le = LabelEncoder()
    y_int = le.fit_transform(y)

    # --- 2. Dimensionality Reduction ---
    # Scientific: Applies algorithms like PCA, LDA, UMAP, and t-SNE to project the 512-dimensional feature vectors into a 2D or 3D space for visualization.
    # Layman's:  Takes the 512-number "fingerprint" for each image and creates a simple 2D map (like a scatter plot) where similar images are placed close together.
    logging.info("Performing dimensionality reduction...")
    n_samples, n_classes = len(y), len(np.unique(y))
    if n_classes < 2:
        raise ValueError("The analysis stage needs images from at least two classes (species folders).")
    pca = PCA(n_components=3); features_df[['PC1', 'PC2', 'PC3']] = pca.fit_transform(X_scaled)
    # LDA gives at most (number of classes - 1) axes, so two classes produce a single axis.
    lda_scores = LDA(n_components=min(n_classes - 1, 2)).fit_transform(X_scaled, y)
    lda_columns = [f'LDA{i + 1}' for i in range(lda_scores.shape[1])]
    features_df[lda_columns] = lda_scores
    # t-SNE requires perplexity < number of samples; 30 is the scikit-learn default.
    tsne = TSNE(n_components=2, random_state=seed, perplexity=min(30, max(1, (n_samples - 1) // 3))); features_df[['TSNE1', 'TSNE2']] = tsne.fit_transform(X_scaled)
    reducer = umap.UMAP(**config['visualization']['umap']); features_df[['UMAP1', 'UMAP2']] = reducer.fit_transform(X_scaled)
    
    # --- 3. Statistical Analysis ---
    # Scientific: Performs a Multivariate Analysis of Variance (MANOVA) to test whether there are statistically significant differences between the means of the species groups based on their principal components.
    # Layman's:  Runs a powerful statistical test to see if the different species groups are mathematically distinct from each other, or if the differences could be due to random chance.
    try:
        logging.info("Performing MANOVA statistical test...")
        manova = MANOVA.from_formula('PC1 + PC2 + PC3 ~ class_name', data=features_df)
        with open(os.path.join(output_dir, f"{project_name}_manova_results.txt"), 'w') as f:
            f.write(str(manova.mv_test()))
        logging.info("  -> MANOVA results saved.")
    except Exception as e:
        logging.warning(f"MANOVA analysis skipped: {e}")

    # --- 4. Plotting & Chart Generation ---
    # Scientific: Generates and saves various visualizations, including 2D scatter plots of the reduced-dimension data and interactive 3D plots.
    # Layman's:  Creates all the charts and graphs, like the 2D maps (PCA, UMAP) and an interactive 3D model of the data that you can spin around.
    logging.info("Generating core visualizations...")
    plot_list = {'PCA': ('PC1', 'PC2'), 'LDA': ('LDA1', 'LDA2'), 'UMAP': ('UMAP1', 'UMAP2')}
    for name, (x_ax, y_ax) in plot_list.items():
        plt.figure(figsize=(12, 8))
        if y_ax in features_df.columns:
            sns.scatterplot(data=features_df, x=x_ax, y=y_ax, hue='class_name', s=60)
        else:  # Two classes give a single LDA axis, shown as one strip per class.
            sns.stripplot(data=features_df, x=x_ax, y='class_name', hue='class_name', s=6, legend=False)
        plt.title(f'{name} Plot');
        plt.savefig(os.path.join(output_dir, f"{project_name}_{name}_2D.png")); plt.close()
        logging.info(f"  -> Saved {name} 2D plot.")
    
    logging.info("Generating interactive 3D PCA plot with convex hulls...")
    try:
        fig = go.Figure()
        colors = px.colors.qualitative.Plotly
        for i, name in enumerate(features_df['class_name'].unique()):
            class_df = features_df[features_df['class_name'] == name]
            points = class_df[['PC1', 'PC2', 'PC3']].values
            fig.add_trace(go.Scatter3d(x=points[:,0], y=points[:,1], z=points[:,2], mode='markers', marker=dict(color=colors[i % len(colors)]), name=name))
            if len(points) >= 4:
                hull = ConvexHull(points)
                fig.add_trace(go.Mesh3d(x=points[:,0], y=points[:,1], z=points[:,2], i=hull.simplices[:,0], j=hull.simplices[:,1], k=hull.simplices[:,2], opacity=0.1, color=colors[i % len(colors)]))
        fig.update_layout(title_text='Interactive 3D PCA with Convex Hulls')
        fig.write_html(os.path.join(output_dir, f"{project_name}_pca_3D_interactive.html"))
        logging.info("  -> Saved interactive 3D PCA plot.")
    except Exception as e:
        logging.warning(f"Could not generate 3D plot: {e}")

    # --- 5. Clustering and Outlier Analysis ---
    # Scientific: Applies unsupervised clustering algorithms (KMeans, HDBSCAN) to find natural groupings in the data and uses methods like Isolation Forest to identify anomalous data points (outliers).
    # Layman's:  Tells the computer to find natural "clumps" in the data without looking at the labels. It also flags any images that seem to be the "odd one out" compared to the rest.
    logging.info("Performing clustering and outlier detection...")
    kmeans = KMeans(n_clusters=n_classes, random_state=seed, n_init=10)
    features_df['kmeans_cluster'] = kmeans.fit_predict(X_scaled)
    logging.info(f"KMeans Silhouette Score: {silhouette_score(X_scaled, features_df['kmeans_cluster']):.3f}")
    logging.info(f"KMeans vs. labels: Adjusted Rand Index {adjusted_rand_score(y_int, features_df['kmeans_cluster']):.3f}, "
                 f"Normalized Mutual Information {normalized_mutual_info_score(y_int, features_df['kmeans_cluster']):.3f}")

    clusterer = hdbscan.HDBSCAN(**config['visualization']['hdbscan'])
    features_df['hdbscan_cluster'] = clusterer.fit_predict(X_scaled)
    n_hdbscan = features_df.loc[features_df['hdbscan_cluster'] != -1, 'hdbscan_cluster'].nunique()
    logging.info(f"HDBSCAN found {n_hdbscan} clusters and left {(features_df['hdbscan_cluster'] == -1).sum()} samples unclustered (label -1).")

    iso_forest = IsolationForest(**config['visualization']['outlier_detection'], random_state=seed); features_df['isolation_outlier'] = iso_forest.fit_predict(X_scaled)
    lof = LocalOutlierFactor(**config['visualization']['outlier_detection']); features_df['lof_outlier'] = lof.fit_predict(X_scaled)
    logging.info(f"Isolation Forest flagged {(features_df['isolation_outlier'] == -1).sum()} potential outliers; Local Outlier Factor flagged {(features_df['lof_outlier'] == -1).sum()}.")
    
    logging.info("Generating t-SNE plot with outliers...")
    plt.figure(figsize=(12, 8)); sns.scatterplot(data=features_df, x='TSNE1', y='TSNE2', hue='class_name', s=60);
    outlier_mask = (features_df['isolation_outlier'] == -1) | (features_df['lof_outlier'] == -1)
    plt.scatter(features_df.loc[outlier_mask, 'TSNE1'], features_df.loc[outlier_mask, 'TSNE2'], c='red', marker='x', s=100, label='Outlier')
    plt.title('t-SNE with Outliers Highlighted'); plt.legend(); plt.savefig(os.path.join(output_dir, f"{project_name}_tsne_with_outliers.png")); plt.close()
    logging.info("  -> Saved t-SNE plot with outliers.")

    # --- 6. Hybrid and Consistency Analysis ---
    # Scientific: Uses a Gaussian Mixture Model (GMM) on the leading principal components to identify samples with high classification ambiguity, which may be indicative of hybrids. Also checks label consistency against each sample's nearest neighbors in the feature space.
    # Layman's:  Looks for plants that seem to be "in-between" two known species. It also double-checks each plant's label by asking, "Are this plant's closest look-alikes also the same species?"
    logging.info("Running GMM for hybrid detection and checking neighbor consistency...")
    try:
        # The mixture is fitted on the leading principal components: a full covariance matrix per
        # component cannot be estimated from hundreds of correlated deep features and a modest number of images.
        n_gmm_pcs = int(max(2, min(20, X_scaled.shape[1], n_samples - n_classes - 1)))
        X_gmm = PCA(n_components=n_gmm_pcs).fit_transform(X_scaled)
        gmm = GaussianMixture(n_components=n_classes, random_state=seed, reg_covar=1e-6)
        gmm.fit(X_gmm)
        probs = gmm.predict_proba(X_gmm)
        features_df['gmm_hybrid_candidate'] = (probs.max(axis=1) < 0.6)
        logging.info(f"Found {features_df['gmm_hybrid_candidate'].sum()} potential hybrid candidates.")
    except ValueError as e:
        logging.warning(f"GMM analysis for hybrid detection failed. This can happen with highly separated data. Error: {e}")
        features_df['gmm_hybrid_candidate'] = False # Ensure column exists even if it fails
    
    # kneighbors() with no argument already leaves each sample out of its own neighbour list.
    neighbor_model = NearestNeighbors(n_neighbors=min(5, n_samples - 1)); neighbor_model.fit(X_scaled)
    neighbors = neighbor_model.kneighbors(return_distance=False)
    label_consistency = [np.mean(y[nbrs] == y[i]) for i, nbrs in enumerate(neighbors)]
    features_df['nn_label_consistency'] = label_consistency
    logging.info(f"Found {len(features_df[features_df['nn_label_consistency'] < 0.5])} samples with low neighbor consistency.")
    
    # --- 7. Explainable AI (SHAP) ---
    # Scientific: Calculates SHAP (SHapley Additive exPlanations) values to determine the contribution of each deep feature to the model's predictions, providing insight into the model's decision-making process.
    # Layman's:  Asks the computer's brain: "To decide this was Species A, which parts of its 'digital fingerprint' were most important to you?" This helps us understand what the computer is actually "looking" at.
    logging.info("Calculating SHAP feature importances...")
    try:
        rf = RandomForestClassifier(n_estimators=100, random_state=seed); rf.fit(X_scaled, y)
        explainer = shap.TreeExplainer(rf); shap_values = np.asarray(explainer.shap_values(X_scaled))
        # Scientific: Multi-class SHAP values have one slice per class; the mean absolute value across classes gives one global importance per feature.
        # Layman's:  Averages the "how much did this number matter?" scores over all species to get one ranking.
        if shap_values.ndim == 3:
            class_axis = 0 if shap_values.shape[0] == len(rf.classes_) and shap_values.shape[1] == X_scaled.shape[0] else 2
            shap_values = np.abs(shap_values).mean(axis=class_axis)
        plt.figure(); shap.summary_plot(shap_values, features_df[feature_columns], plot_type='bar', show=False, plot_size=(10, 8));
        plt.tight_layout(); plt.savefig(os.path.join(output_dir, f"{project_name}_shap_summary.png")); plt.close()
        logging.info("  -> Saved SHAP summary plot.")
    except Exception as e:
        logging.warning(f"SHAP analysis failed. Is `shap` installed? Error: {e}")

    # --- 8. Final Reports & Clean-up Classifier ---
    # Scientific: Generates a final confusion matrix and a summary CSV for manual review. Also trains a final classifier on data with outliers removed to report a "clean" accuracy score.
    # Layman's:  Creates a final "report card" (confusion matrix) to see where the computer got confused. It also creates a master spreadsheet that flags all the weird or interesting plants for a human to look at.
    logging.info("Generating final summary reports...")
    # KMeans cluster numbers are arbitrary, so the columns are labelled by cluster number, not by species name.
    cm = pd.crosstab(features_df['class_name'], features_df['kmeans_cluster'])
    plt.figure(figsize=(10, 8)); sns.heatmap(cm, annot=True, fmt='d')
    plt.title("KMeans Cluster vs. True Label"); plt.xlabel("KMeans Cluster"); plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{project_name}_kmeans_confusion_matrix.png")); plt.close()
    
    review_cols = ['filepath', 'class_name', 'kmeans_cluster', 'hdbscan_cluster', 'isolation_outlier', 'lof_outlier', 'nn_label_consistency', 'gmm_hybrid_candidate']
    features_df[review_cols].to_csv(os.path.join(output_dir, f"{project_name}_suspect_samples_for_review.csv"), index=False)
    
    # Scientific: Accuracy is estimated by stratified k-fold cross-validation, so every sample is scored by a model that never saw it. Scoring a model on its own training data would report close to 100% regardless of the data.
    # Layman's:  Instead of letting the computer grade its own homework, we hide part of the data, train on the rest, and test on the hidden part, several times over.
    clean_idx = ((features_df['isolation_outlier'] != -1) & (features_df['lof_outlier'] != -1)).values
    smallest_class = pd.Series(y[clean_idx]).value_counts().min()
    if smallest_class >= 2:
        cv = StratifiedKFold(n_splits=int(min(5, smallest_class)), shuffle=True, random_state=seed)
        scores = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=seed), X_scaled[clean_idx], y[clean_idx], cv=cv)
        logging.info(f"Random Forest {cv.get_n_splits()}-fold cross-validated accuracy after removing outliers: {scores.mean():.3f} (+/- {scores.std():.3f})")
    else:
        logging.warning("Cross-validated accuracy skipped: a class has fewer than 2 samples after removing outliers.")
    
    logging.info("--- Visualization and Analysis Complete ---")


# --- MAIN ORCHESTRATOR ---
def main(config_path, run_train=False, run_extract=False, run_visualize=False):
    # --- PIPELINE CONDUCTOR ---
    # Scientific: The main function that orchestrates the entire pipeline, calling the training, extraction, and visualization stages based on the provided configuration and command-line flags.
    # Layman's:  The "manager" of the whole project. It reads the settings, then tells the training, feature extraction, and visualization workers when to start their jobs in the correct order.
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        logging.error(f"Configuration file not found at '{config_path}'. Please create it or check the path.")
        return 1

    os.makedirs(config['output_dir'], exist_ok=True)
    set_seed(config.get('seed', 42))
    
    # The images are only needed for training and feature extraction; the analysis stage works from the saved features.
    all_samples, class_names = [], []
    if run_train or run_extract:
        all_samples, class_names = find_image_files(
            config['image_data_root'], config.get('exclude_dirs', []), config.get('exclude_files', [])
        )
        if not all_samples:
            logging.error(f"No .png, .jpg or .jpeg images found under {config['image_data_root']}.")
            return 1

    model_path = os.path.join(config['output_dir'], f"{config['project_name']}_best_model.pth")
    features_df = None

    if run_train:
        model_path = run_training(config, all_samples, class_names)
    elif run_extract and not os.path.exists(model_path):
        logging.error(f"Training is skipped, but no model found at {model_path}. Please train a model first or provide a valid path.")
        return 1

    if run_extract:
        features_df = run_feature_extraction(config, model_path, all_samples, class_names)

    if run_visualize:
        if features_df is None:
            # Features saved by an earlier run are reused, so --visualize alone needs no model or images.
            features_path = os.path.join(config['output_dir'], config['feature_extraction']['output_csv_name'])
            if not os.path.exists(features_path):
                logging.error(f"Visualization is enabled, but no features CSV found at {features_path}. Please run the feature extraction stage first.")
                return 1
            logging.info(f"Loading features from {features_path} for visualization.")
            features_df = pd.read_csv(features_path)
        
        run_visualization(config, features_df)
        
    logging.info("GINGER pipeline has finished.")
    return 0

if __name__ == "__main__":
    # --- SCRIPT ENTRY POINT ---
    # Scientific: This block executes when the script is run directly. It parses command-line arguments to determine which pipeline stages to activate.
    # Laymen's:  This is where everything starts. When you run the Python script, this part reads the flags you added (like --train or --visualize) to know what to do.
    parser = argparse.ArgumentParser(description="GINGER: Unified Deep Learning Pipeline for Species Analysis.")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to the YAML configuration file.')
    parser.add_argument('--train', action='store_true', help='Run the training stage.')
    parser.add_argument('--extract', action='store_true', help='Run the feature extraction stage.')
    parser.add_argument('--visualize', action='store_true', help='Run the visualization and analysis stage.')
    args = parser.parse_args()
    if not (args.train or args.extract or args.visualize):
        parser.error("Choose at least one stage to run: --train, --extract and/or --visualize.")
    raise SystemExit(main(args.config, run_train=args.train, run_extract=args.extract, run_visualize=args.visualize))