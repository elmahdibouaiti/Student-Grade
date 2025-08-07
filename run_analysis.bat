@echo off
echo ================================================
echo PROJET: Prediction de notes avec regression lineaire
echo ================================================
echo.

echo Installation des dependances...
pip install -r requirements.txt

echo.
echo Lancement de l'analyse...
python main.py

echo.
echo Analyse terminee!
pause