import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def create_sample_data(n_students=100, random_state=42):
    """
    Crée un jeu de données d'exemple plus large pour les tests
    
    Args:
        n_students (int): Nombre d'étudiants à générer
        random_state (int): Graine pour la reproductibilité
    
    Returns:
        pd.DataFrame: Dataset généré
    """
    np.random.seed(random_state)
    
    # Génération de données corrélées
    data = {}
    
    # Variables indépendantes (normalisées)
    data['Hours_Studied'] = np.random.normal(0, 1, n_students)
    data['Attendance'] = np.random.normal(0, 1, n_students)
    data['Assignments_Completed'] = np.random.normal(0, 1, n_students)
    data['Participation'] = np.random.normal(0, 1, n_students)
    
    # Variable dépendante avec corrélations réalistes
    data['Final_Grade'] = (
        0.4 * data['Assignments_Completed'] +
        0.3 * data['Attendance'] +
        0.2 * data['Hours_Studied'] +
        0.1 * data['Participation'] +
        np.random.normal(0, 0.3, n_students)  # Bruit
    )
    
    return pd.DataFrame(data)

def plot_correlation_heatmap(data, title="Matrice de Corrélation"):
    """
    Affiche une heatmap de corrélation améliorée
    
    Args:
        data (pd.DataFrame): Données à analyser
        title (str): Titre du graphique
    """
    plt.figure(figsize=(10, 8))
    
    # Calcul de la matrice de corrélation
    corr_matrix = data.corr()
    
    # Création de la heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, 
                mask=mask,
                annot=True, 
                cmap='RdBu_r', 
                center=0,
                square=True,
                fmt='.3f',
                cbar_kws={"shrink": .8})
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_distribution_analysis(data, target_col='Final_Grade'):
    """
    Analyse la distribution des variables
    
    Args:
        data (pd.DataFrame): Données à analyser
        target_col (str): Nom de la variable cible
    """
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    n_cols = len(numeric_cols)
    
    fig, axes = plt.subplots(2, (n_cols + 1) // 2, figsize=(15, 8))
    axes = axes.ravel()
    
    for i, col in enumerate(numeric_cols):
        axes[i].hist(data[col], bins=20, alpha=0.7, edgecolor='black')
        axes[i].set_title(f'Distribution de {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Fréquence')
        axes[i].grid(True, alpha=0.3)
    
    # Masquer les axes non utilisés
    for i in range(n_cols, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def plot_cluster_analysis(data, cluster_col='Cluster', features=None):
    """
    Analyse détaillée des clusters
    
    Args:
        data (pd.DataFrame): Données avec clusters
        cluster_col (str): Nom de la colonne des clusters
        features (list): Liste des caractéristiques à analyser
    """
    if features is None:
        features = ['Hours_Studied', 'Attendance', 'Assignments_Completed', 'Participation']
    
    n_clusters = data[cluster_col].nunique()
    
    # Graphique en radar pour chaque cluster
    fig, axes = plt.subplots(1, n_clusters, figsize=(5*n_clusters, 5), subplot_kw=dict(projection='polar'))
    
    if n_clusters == 1:
        axes = [axes]
    
    for cluster_id in range(n_clusters):
        cluster_data = data[data[cluster_col] == cluster_id]
        cluster_means = cluster_data[features].mean()
        
        # Angles pour le graphique radar
        angles = np.linspace(0, 2*np.pi, len(features), endpoint=False).tolist()
        angles += angles[:1]  # Fermer le cercle
        
        values = cluster_means.tolist()
        values += values[:1]  # Fermer le cercle
        
        axes[cluster_id].plot(angles, values, 'o-', linewidth=2, label=f'Cluster {cluster_id}')
        axes[cluster_id].fill(angles, values, alpha=0.25)
        axes[cluster_id].set_xticks(angles[:-1])
        axes[cluster_id].set_xticklabels(features)
        axes[cluster_id].set_title(f'Cluster {cluster_id}\n({len(cluster_data)} étudiants)', 
                                  fontweight='bold')
        axes[cluster_id].grid(True)
    
    plt.tight_layout()
    plt.show()

def evaluate_model_performance(y_true, y_pred, model_name="Modèle"):
    """
    Évalue les performances d'un modèle de classification
    
    Args:
        y_true: Vraies étiquettes
        y_pred: Prédictions
        model_name (str): Nom du modèle
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    print(f"\n=== ÉVALUATION DU {model_name.upper()} ===")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred, average='weighted'):.3f}")
    print(f"Recall: {recall_score(y_true, y_pred, average='weighted'):.3f}")
    print(f"F1-Score: {f1_score(y_true, y_pred, average='weighted'):.3f}")
    
    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Matrice de Confusion - {model_name}')
    plt.ylabel('Vraies Étiquettes')
    plt.xlabel('Prédictions')
    plt.show()

def export_results(analyzer, output_path="results/"):
    """
    Exporte les résultats de l'analyse
    
    Args:
        analyzer: Instance de StudentPerformanceAnalyzer
        output_path (str): Chemin de sortie
    """
    import os
    
    # Créer le dossier de sortie
    os.makedirs(output_path, exist_ok=True)
    
    # Exporter les données avec clusters
    if 'Cluster' in analyzer.data.columns:
        analyzer.data.to_csv(f"{output_path}data_with_clusters.csv", index=False)
        print(f"✅ Données avec clusters exportées: {output_path}data_with_clusters.csv")
    
    # Exporter les composantes principales
    if analyzer.pca_model is not None:
        components_df = pd.DataFrame(
            analyzer.pca_model.components_.T,
            columns=[f'PC{i+1}' for i in range(analyzer.pca_model.n_components_)],
            index=analyzer.features
        )
        components_df.to_csv(f"{output_path}pca_components.csv")
        print(f"✅ Composantes PCA exportées: {output_path}pca_components.csv")
    
    # Exporter les coefficients du modèle linéaire
    if analyzer.linear_model is not None:
        coefficients_df = pd.DataFrame({
            'Variable': analyzer.features,
            'Coefficient': analyzer.linear_model.coef_
        })
        coefficients_df.to_csv(f"{output_path}linear_coefficients.csv", index=False)
        print(f"✅ Coefficients de régression exportés: {output_path}linear_coefficients.csv")
    
    print(f"\n📁 Tous les résultats sont disponibles dans: {output_path}")

def generate_prediction_interface():
    """
    Crée une interface simple pour faire des prédictions
    """
    print("\n" + "="*50)
    print("INTERFACE DE PRÉDICTION")
    print("="*50)
    
    print("\nEntrez les caractéristiques de l'étudiant (valeurs normalisées entre -2 et 2):")
    
    try:
        hours = float(input("Heures d'étude (Hours_Studied): "))
        attendance = float(input("Assiduité (Attendance): "))
        assignments = float(input("Devoirs terminés (Assignments_Completed): "))
        participation = float(input("Participation (Participation): "))
        
        return hours, attendance, assignments, participation
    
    except ValueError:
        print("❌ Erreur: Veuillez entrer des valeurs numériques valides.")
        return None