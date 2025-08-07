import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.metrics import silhouette_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class StudentPerformanceAnalyzer:
    """Classe principale pour l'analyse des performances étudiantes"""
    
    def __init__(self, data_path):
        """
        Initialise l'analyseur avec les données
        
        Args:
            data_path (str): Chemin vers le fichier CSV des données
        """
        self.data = pd.read_csv(data_path)
        self.features = ['Hours_Studied', 'Attendance', 'Assignments_Completed', 'Participation']
        self.target = 'Final_Grade'
        self.pca_model = None
        self.kmeans_model = None
        self.linear_model = None
        self.logistic_model = None
        
    def load_and_explore_data(self):
        """Charge et explore les données"""
        print("=== EXPLORATION DES DONNÉES ===")
        print(f"Forme du dataset: {self.data.shape}")
        print(f"Variables: {list(self.data.columns)}")
        print("\nStatistiques descriptives:")
        print(self.data.describe())
        
        print("\nMatrice de corrélation:")
        correlation_matrix = self.data.corr()
        print(correlation_matrix)
        
        # Visualisation de la matrice de corrélation
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Matrice de Corrélation des Variables')
        plt.tight_layout()
        plt.show()
        
        return self.data
    
    def perform_pca(self, n_components=2):
        """
        Effectue une Analyse en Composantes Principales
        
        Args:
            n_components (int): Nombre de composantes principales
        """
        print("\n=== ANALYSE EN COMPOSANTES PRINCIPALES (ACP) ===")
        
        X = self.data[self.features]
        
        # Application de l'ACP
        self.pca_model = PCA(n_components=n_components)
        X_pca = self.pca_model.fit_transform(X)
        
        # Variance expliquée
        explained_variance = self.pca_model.explained_variance_ratio_
        print(f"Variance expliquée par PC1: {explained_variance[0]:.3f} ({explained_variance[0]*100:.1f}%)")
        print(f"Variance expliquée par PC2: {explained_variance[1]:.3f} ({explained_variance[1]*100:.1f}%)")
        print(f"Variance totale expliquée: {sum(explained_variance):.3f} ({sum(explained_variance)*100:.1f}%)")
        
        # Composantes principales
        components_df = pd.DataFrame(
            self.pca_model.components_.T,
            columns=[f'PC{i+1}' for i in range(n_components)],
            index=self.features
        )
        print("\nComposantes principales:")
        print(components_df)
        
        # Visualisation
        plt.figure(figsize=(12, 5))
        
        # Graphique des individus
        plt.subplot(1, 2, 1)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=self.data[self.target], 
                            cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, label='Note Finale')
        plt.xlabel(f'PC1 ({explained_variance[0]*100:.1f}%)')
        plt.ylabel(f'PC2 ({explained_variance[1]*100:.1f}%)')
        plt.title('Projection des Étudiants sur PC1-PC2')
        plt.grid(True, alpha=0.3)
        
        # Cercle des corrélations
        plt.subplot(1, 2, 2)
        for i, feature in enumerate(self.features):
            plt.arrow(0, 0, components_df.iloc[i, 0], components_df.iloc[i, 1], 
                     head_width=0.05, head_length=0.05, fc='red', ec='red')
            plt.text(components_df.iloc[i, 0]*1.1, components_df.iloc[i, 1]*1.1, 
                    feature, fontsize=10, ha='center')
        
        circle = plt.Circle((0, 0), 1, fill=False, color='black', linestyle='--')
        plt.gca().add_patch(circle)
        plt.xlim(-1.2, 1.2)
        plt.ylim(-1.2, 1.2)
        plt.xlabel(f'PC1 ({explained_variance[0]*100:.1f}%)')
        plt.ylabel(f'PC2 ({explained_variance[1]*100:.1f}%)')
        plt.title('Cercle des Corrélations')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        plt.tight_layout()
        plt.show()
        
        return X_pca, components_df
    
    def perform_clustering(self, n_clusters=3):
        """
        Effectue un clustering K-means
        
        Args:
            n_clusters (int): Nombre de clusters
        """
        print(f"\n=== CLUSTERING K-MEANS (k={n_clusters}) ===")
        
        X = self.data[self.features]
        
        # Application du K-means
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = self.kmeans_model.fit_predict(X)
        
        # Score de silhouette
        silhouette_avg = silhouette_score(X, clusters)
        print(f"Score de silhouette moyen: {silhouette_avg:.3f}")
        
        # Ajout des clusters aux données
        self.data['Cluster'] = clusters
        
        # Analyse des clusters
        print("\nCaractéristiques des clusters:")
        for i in range(n_clusters):
            cluster_data = self.data[self.data['Cluster'] == i]
            print(f"\nCluster {i} ({len(cluster_data)} étudiants):")
            print(cluster_data[self.features + [self.target]].mean())
        
        # Visualisation avec PCA
        if self.pca_model is not None:
            X_pca = self.pca_model.transform(X)
            
            plt.figure(figsize=(10, 8))
            colors = ['red', 'blue', 'green', 'orange', 'purple']
            
            for i in range(n_clusters):
                cluster_mask = clusters == i
                plt.scatter(X_pca[cluster_mask, 0], X_pca[cluster_mask, 1], 
                           c=colors[i], label=f'Cluster {i}', alpha=0.7, s=100)
            
            # Centres des clusters dans l'espace PCA
            centers_pca = self.pca_model.transform(self.kmeans_model.cluster_centers_)
            plt.scatter(centers_pca[:, 0], centers_pca[:, 1], 
                       c='black', marker='x', s=200, linewidths=3, label='Centroïdes')
            
            plt.xlabel('PC1')
            plt.ylabel('PC2')
            plt.title('Clustering K-means dans l\'espace PCA')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
        
        return clusters
    
    def linear_regression_analysis(self):
        """Effectue une analyse par régression linéaire"""
        print("\n=== RÉGRESSION LINÉAIRE ===")
        
        X = self.data[self.features]
        y = self.data[self.target]
        
        # Division train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Entraînement du modèle
        self.linear_model = LinearRegression()
        self.linear_model.fit(X_train, y_train)
        
        # Prédictions
        y_pred_train = self.linear_model.predict(X_train)
        y_pred_test = self.linear_model.predict(X_test)
        
        # Métriques
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        mse_test = mean_squared_error(y_test, y_pred_test)
        
        print(f"R² (entraînement): {r2_train:.3f}")
        print(f"R² (test): {r2_test:.3f}")
        print(f"MSE (test): {mse_test:.3f}")
        
        # Coefficients
        coefficients = pd.DataFrame({
            'Variable': self.features,
            'Coefficient': self.linear_model.coef_
        }).sort_values('Coefficient', key=abs, ascending=False)
        
        print("\nCoefficients du modèle:")
        print(coefficients)
        print(f"Intercept: {self.linear_model.intercept_:.3f}")
        
        # Visualisation des résultats
        plt.figure(figsize=(15, 5))
        
        # Graphique des coefficients
        plt.subplot(1, 3, 1)
        plt.barh(coefficients['Variable'], coefficients['Coefficient'])
        plt.xlabel('Coefficient')
        plt.title('Impact des Variables sur la Note Finale')
        plt.grid(True, alpha=0.3)
        
        # Prédictions vs réalité
        plt.subplot(1, 3, 2)
        plt.scatter(y_test, y_pred_test, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Notes Réelles')
        plt.ylabel('Notes Prédites')
        plt.title(f'Prédictions vs Réalité (R² = {r2_test:.3f})')
        plt.grid(True, alpha=0.3)
        
        # Résidus
        plt.subplot(1, 3, 3)
        residuals = y_test - y_pred_test
        plt.scatter(y_pred_test, residuals, alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Notes Prédites')
        plt.ylabel('Résidus')
        plt.title('Analyse des Résidus')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return self.linear_model, r2_test, mse_test
    
    def logistic_regression_analysis(self):
        """Effectue une classification binaire avec régression logistique"""
        print("\n=== CLASSIFICATION BINAIRE (RÉGRESSION LOGISTIQUE) ===")
        
        X = self.data[self.features]
        y = self.data[self.target]
        
        # Binarisation basée sur la médiane
        median_grade = y.median()
        y_binary = (y >= median_grade).astype(int)
        
        print(f"Seuil de réussite (médiane): {median_grade:.3f}")
        print(f"Répartition: {sum(y_binary)} réussites, {len(y_binary) - sum(y_binary)} échecs")
        
        # Division train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_binary, test_size=0.3, random_state=42
        )
        
        # Entraînement du modèle
        self.logistic_model = LogisticRegression(random_state=42)
        self.logistic_model.fit(X_train, y_train)
        
        # Prédictions
        y_pred_proba = self.logistic_model.predict_proba(X_test)[:, 1]
        y_pred = self.logistic_model.predict(X_test)
        
        # Métriques
        auc_score = roc_auc_score(y_test, y_pred_proba)
        print(f"AUC Score: {auc_score:.3f}")
        
        # Rapport de classification
        print("\nRapport de classification:")
        print(classification_report(y_test, y_pred))
        
        # Coefficients
        coefficients = pd.DataFrame({
            'Variable': self.features,
            'Coefficient': self.logistic_model.coef_[0]
        }).sort_values('Coefficient', key=abs, ascending=False)
        
        print("Coefficients du modèle logistique:")
        print(coefficients)
        
        # Courbe ROC
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(12, 5))
        
        # Courbe ROC
        plt.subplot(1, 2, 1)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taux de Faux Positifs')
        plt.ylabel('Taux de Vrais Positifs')
        plt.title('Courbe ROC')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        # Coefficients
        plt.subplot(1, 2, 2)
        plt.barh(coefficients['Variable'], coefficients['Coefficient'])
        plt.xlabel('Coefficient')
        plt.title('Impact des Variables sur la Probabilité de Réussite')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return self.logistic_model, auc_score
    
    def generate_report(self):
        """Génère un rapport complet de l'analyse"""
        print("\n" + "="*60)
        print("RAPPORT COMPLET D'ANALYSE")
        print("="*60)
        
        print("\n1. RÉSUMÉ DES DONNÉES:")
        print(f"   - Nombre d'étudiants: {len(self.data)}")
        print(f"   - Variables prédictives: {len(self.features)}")
        print(f"   - Note moyenne: {self.data[self.target].mean():.3f}")
        print(f"   - Écart-type des notes: {self.data[self.target].std():.3f}")
        
        if self.pca_model is not None:
            print("\n2. ANALYSE EN COMPOSANTES PRINCIPALES:")
            variance_explained = sum(self.pca_model.explained_variance_ratio_)
            print(f"   - Variance expliquée (2 composantes): {variance_explained*100:.1f}%")
            
        if 'Cluster' in self.data.columns:
            print("\n3. CLUSTERING:")
            n_clusters = len(self.data['Cluster'].unique())
            print(f"   - Nombre de clusters: {n_clusters}")
            for i in range(n_clusters):
                cluster_size = sum(self.data['Cluster'] == i)
                cluster_avg_grade = self.data[self.data['Cluster'] == i][self.target].mean()
                print(f"   - Cluster {i}: {cluster_size} étudiants, note moyenne: {cluster_avg_grade:.3f}")
        
        if self.linear_model is not None:
            print("\n4. RÉGRESSION LINÉAIRE:")
            X_test = self.data[self.features].iloc[-3:]  # Approximation pour le test
            y_test = self.data[self.target].iloc[-3:]
            y_pred = self.linear_model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            print(f"   - R² du modèle: {r2:.3f}")
            print(f"   - Variable la plus importante: {self.features[np.argmax(np.abs(self.linear_model.coef_))]}")
        
        if self.logistic_model is not None:
            print("\n5. CLASSIFICATION BINAIRE:")
            print(f"   - Modèle: Régression Logistique")
            print(f"   - Performance: Voir AUC score ci-dessus")
        
        print("\n6. RECOMMANDATIONS:")
        print("   - Cibler les étudiants du cluster 'En difficulté'")
        print("   - Renforcer le suivi des devoirs (Assignments_Completed)")
        print("   - Améliorer l'assiduité (Attendance)")
        print("   - Encourager la participation en classe")
        
        print("\n" + "="*60)