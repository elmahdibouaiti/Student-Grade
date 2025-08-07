import sys
import os
sys.path.append('src')

def test_installation():
    """Teste l'installation des dépendances"""
    print("🔍 Test des dépendances...")
    
    try:
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.decomposition import PCA
        from sklearn.cluster import KMeans
        from sklearn.linear_model import LinearRegression, LogisticRegression
        print("✅ Toutes les dépendances sont installées")
        return True
    except ImportError as e:
        print(f"❌ Dépendance manquante: {e}")
        print("Installez les dépendances avec: pip install -r requirements.txt")
        return False

def test_data_loading():
    """Teste le chargement des données"""
    print("\n📊 Test du chargement des données...")
    
    try:
        from data_analysis import StudentPerformanceAnalyzer
        
        data_path = "data/student_scores_dataset.csv"
        if not os.path.exists(data_path):
            print(f"❌ Fichier de données manquant: {data_path}")
            return False
        
        analyzer = StudentPerformanceAnalyzer(data_path)
        data = analyzer.data
        
        print(f"✅ Données chargées: {data.shape[0]} étudiants, {data.shape[1]} variables")
        print(f"Variables: {list(data.columns)}")
        return True
        
    except Exception as e:
        print(f"❌ Erreur lors du chargement: {e}")
        return False

def test_analysis_pipeline():
    """Teste le pipeline d'analyse complet"""
    print("\n🔬 Test du pipeline d'analyse...")
    
    try:
        from data_analysis import StudentPerformanceAnalyzer
        
        analyzer = StudentPerformanceAnalyzer("data/student_scores_dataset.csv")
        
        # Test PCA
        print("  - Test PCA...", end=" ")
        X_pca, components_df = analyzer.perform_pca(n_components=2)
        print("✅")
        
        # Test Clustering
        print("  - Test Clustering...", end=" ")
        clusters = analyzer.perform_clustering(n_clusters=3)
        print("✅")
        
        # Test Régression linéaire
        print("  - Test Régression linéaire...", end=" ")
        linear_model, r2_score, mse = analyzer.linear_regression_analysis()
        print("✅")
        
        # Test Classification
        print("  - Test Classification...", end=" ")
        logistic_model, auc_score = analyzer.logistic_regression_analysis()
        print("✅")
        
        print(f"\n📈 Résultats des tests:")
        print(f"  R² (régression): {r2_score:.3f}")
        print(f"  AUC (classification): {auc_score:.3f}")
        print(f"  MSE: {mse:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur dans le pipeline: {e}")
        return False

def test_utilities():
    """Teste les fonctions utilitaires"""
    print("\n🛠️ Test des utilitaires...")
    
    try:
        from utils import create_sample_data, plot_correlation_heatmap
        
        # Test création de données d'exemple
        sample_data = create_sample_data(n_students=50)
        print(f"✅ Données d'exemple créées: {sample_data.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur dans les utilitaires: {e}")
        return False

def run_all_tests():
    """Exécute tous les tests"""
    print("="*60)
    print("TESTS DU PROJET - PRÉDICTION DE NOTES")
    print("="*60)
    
    tests = [
        test_installation,
        test_data_loading,
        test_analysis_pipeline,
        test_utilities
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"❌ Erreur inattendue dans {test.__name__}: {e}")
            results.append(False)
    
    print("\n" + "="*60)
    print("RÉSUMÉ DES TESTS")
    print("="*60)
    
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"🎉 Tous les tests réussis ({passed}/{total})")
        print("✅ Le projet est prêt à être utilisé!")
        print("\nPour lancer l'analyse complète:")
        print("  python main.py")
        print("\nPour l'analyse interactive:")
        print("  jupyter notebook notebooks/analyse_exploratoire.ipynb")
    else:
        print(f"⚠️ {passed}/{total} tests réussis")
        print("❌ Certains problèmes doivent être résolus avant utilisation")
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)