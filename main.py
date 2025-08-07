from src.data_analysis import StudentPerformanceAnalyzer
import os

def main():
    """Fonction principale d'exécution de l'analyse"""
    
    print("="*60)
    print("ANALYSE DES PERFORMANCES ÉTUDIANTES")
    print("Prédiction de notes avec régression linéaire")
    print("="*60)
    
    # Chemin vers les données
    data_path = "data/student_scores_dataset.csv"
    
    # Vérification de l'existence du fichier
    if not os.path.exists(data_path):
        print(f"Erreur: Le fichier {data_path} n'existe pas.")
        return
    
    # Initialisation de l'analyseur
    analyzer = StudentPerformanceAnalyzer(data_path)
    
    try:
        # 1. Exploration des données
        print("\n🔍 ÉTAPE 1: Exploration des données")
        analyzer.load_and_explore_data()
        
        # 2. Analyse en Composantes Principales (ACP)
        print("\n📊 ÉTAPE 2: Analyse en Composantes Principales")
        X_pca, components_df = analyzer.perform_pca(n_components=2)
        
        # 3. Clustering K-means
        print("\n🎯 ÉTAPE 3: Clustering K-means")
        clusters = analyzer.perform_clustering(n_clusters=3)
        
        # 4. Régression linéaire
        print("\n📈 ÉTAPE 4: Régression linéaire")
        linear_model, r2_score, mse = analyzer.linear_regression_analysis()
        
        # 5. Classification binaire
        print("\n🎲 ÉTAPE 5: Classification binaire")
        logistic_model, auc_score = analyzer.logistic_regression_analysis()
        
        # 6. Rapport final
        print("\n📋 ÉTAPE 6: Génération du rapport")
        analyzer.generate_report()
        
        print("\n✅ Analyse terminée avec succès!")
        print("\nRésultats principaux:")
        print(f"  • R² (régression linéaire): {r2_score:.3f}")
        print(f"  • AUC (classification): {auc_score:.3f}")
        print(f"  • MSE (erreur quadratique): {mse:.3f}")
        
    except Exception as e:
        print(f"\n❌ Erreur lors de l'analyse: {str(e)}")
        print("Vérifiez que toutes les dépendances sont installées:")
        print("pip install -r requirements.txt")

if __name__ == "__main__":
    main()