"""
Script pour générer un dataset étendu avec plus d'étudiants
"""

import pandas as pd
import numpy as np

def generate_realistic_student_data(n_students=200, random_state=42):
    """
    Génère un dataset réaliste d'étudiants avec corrélations appropriées
    
    Args:
        n_students (int): Nombre d'étudiants à générer
        random_state (int): Graine pour la reproductibilité
    
    Returns:
        pd.DataFrame: Dataset généré
    """
    np.random.seed(random_state)
    
    # Génération de profils d'étudiants avec différents niveaux
    profiles = {
        'excellent': 0.15,    # 15% d'excellents étudiants
        'good': 0.25,         # 25% de bons étudiants
        'average': 0.35,      # 35% d'étudiants moyens
        'struggling': 0.20,   # 20% d'étudiants en difficulté
        'failing': 0.05       # 5% d'étudiants en échec
    }
    
    data = []
    
    for profile, proportion in profiles.items():
        n_profile = int(n_students * proportion)
        
        if profile == 'excellent':
            # Étudiants excellents : toutes les variables élevées
            hours = np.random.normal(1.2, 0.3, n_profile)
            attendance = np.random.normal(1.1, 0.2, n_profile)
            assignments = np.random.normal(1.3, 0.2, n_profile)
            participation = np.random.normal(0.9, 0.3, n_profile)
            
        elif profile == 'good':
            # Bons étudiants : variables généralement positives
            hours = np.random.normal(0.7, 0.4, n_profile)
            attendance = np.random.normal(0.8, 0.3, n_profile)
            assignments = np.random.normal(0.9, 0.3, n_profile)
            participation = np.random.normal(0.6, 0.4, n_profile)
            
        elif profile == 'average':
            # Étudiants moyens : variables autour de 0
            hours = np.random.normal(0.1, 0.5, n_profile)
            attendance = np.random.normal(0.2, 0.4, n_profile)
            assignments = np.random.normal(0.3, 0.4, n_profile)
            participation = np.random.normal(0.1, 0.5, n_profile)
            
        elif profile == 'struggling':
            # Étudiants en difficulté : variables négatives
            hours = np.random.normal(-0.6, 0.4, n_profile)
            attendance = np.random.normal(-0.5, 0.3, n_profile)
            assignments = np.random.normal(-0.7, 0.3, n_profile)
            participation = np.random.normal(-0.4, 0.4, n_profile)
            
        else:  # failing
            # Étudiants en échec : toutes les variables très négatives
            hours = np.random.normal(-1.1, 0.3, n_profile)
            attendance = np.random.normal(-1.0, 0.2, n_profile)
            assignments = np.random.normal(-1.2, 0.2, n_profile)
            participation = np.random.normal(-0.9, 0.3, n_profile)
        
        # Calcul de la note finale avec corrélations réalistes et du bruit
        final_grades = (
            0.40 * assignments +      # Les devoirs ont le plus d'impact
            0.30 * attendance +       # L'assiduité est importante
            0.20 * hours +           # Les heures d'étude comptent
            0.10 * participation +    # La participation a un impact moindre
            np.random.normal(0, 0.2, n_profile)  # Bruit réaliste
        )
        
        # Ajout des données du profil
        for i in range(n_profile):
            data.append({
                'Hours_Studied': round(hours[i], 2),
                'Attendance': round(attendance[i], 2),
                'Assignments_Completed': round(assignments[i], 2),
                'Participation': round(participation[i], 2),
                'Final_Grade': round(final_grades[i], 2),
                'Student_Profile': profile
            })
    
    # Création du DataFrame et mélange des données
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Suppression de la colonne profil pour l'analyse (mais on peut la garder pour validation)
    df_analysis = df.drop('Student_Profile', axis=1)
    
    return df_analysis, df  # Retourne les deux versions

def add_outliers(df, n_outliers=5, random_state=42):
    """
    Ajoute quelques outliers réalistes au dataset
    
    Args:
        df (pd.DataFrame): Dataset de base
        n_outliers (int): Nombre d'outliers à ajouter
        random_state (int): Graine pour la reproductibilité
    
    Returns:
        pd.DataFrame: Dataset avec outliers
    """
    np.random.seed(random_state)
    
    outliers = []
    
    for i in range(n_outliers):
        # Différents types d'outliers
        outlier_type = np.random.choice(['genius', 'lazy_genius', 'hard_worker_low_grade', 'inconsistent'])
        
        if outlier_type == 'genius':
            # Étudiant brillant avec peu d'effort
            outlier = {
                'Hours_Studied': np.random.normal(-0.5, 0.2),
                'Attendance': np.random.normal(0.3, 0.2),
                'Assignments_Completed': np.random.normal(0.8, 0.1),
                'Participation': np.random.normal(1.5, 0.2),
                'Final_Grade': np.random.normal(1.4, 0.1)
            }
        elif outlier_type == 'lazy_genius':
            # Étudiant intelligent mais paresseux
            outlier = {
                'Hours_Studied': np.random.normal(-1.2, 0.2),
                'Attendance': np.random.normal(-0.8, 0.2),
                'Assignments_Completed': np.random.normal(-0.5, 0.2),
                'Participation': np.random.normal(-0.3, 0.2),
                'Final_Grade': np.random.normal(0.8, 0.2)
            }
        elif outlier_type == 'hard_worker_low_grade':
            # Étudiant travailleur mais avec des difficultés
            outlier = {
                'Hours_Studied': np.random.normal(1.5, 0.2),
                'Attendance': np.random.normal(1.2, 0.1),
                'Assignments_Completed': np.random.normal(1.1, 0.1),
                'Participation': np.random.normal(0.8, 0.2),
                'Final_Grade': np.random.normal(-0.3, 0.2)
            }
        else:  # inconsistent
            # Étudiant avec des résultats incohérents
            outlier = {
                'Hours_Studied': np.random.normal(0.8, 0.3),
                'Attendance': np.random.normal(-0.5, 0.2),
                'Assignments_Completed': np.random.normal(1.2, 0.2),
                'Participation': np.random.normal(-0.8, 0.2),
                'Final_Grade': np.random.normal(0.1, 0.3)
            }
        
        # Arrondir les valeurs
        for key in outlier:
            outlier[key] = round(outlier[key], 2)
        
        outliers.append(outlier)
    
    # Ajouter les outliers au dataset
    outliers_df = pd.DataFrame(outliers)
    extended_df = pd.concat([df, outliers_df], ignore_index=True)
    
    return extended_df

if __name__ == "__main__":
    print("Génération d'un dataset étendu...")
    
    # Génération du dataset principal
    df_analysis, df_with_profiles = generate_realistic_student_data(n_students=200)
    
    # Ajout d'outliers
    df_final = add_outliers(df_analysis, n_outliers=8)
    
    # Sauvegarde
    df_final.to_csv('student_scores_extended.csv', index=False)
    df_with_profiles.to_csv('student_scores_with_profiles.csv', index=False)
    
    print(f"✅ Dataset étendu créé: {len(df_final)} étudiants")
    print(f"📊 Statistiques du dataset:")
    print(df_final.describe())
    
    print(f"\n📁 Fichiers créés:")
    print(f"  - student_scores_extended.csv ({len(df_final)} étudiants)")
    print(f"  - student_scores_with_profiles.csv (avec profils pour validation)")