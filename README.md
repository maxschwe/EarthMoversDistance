# Forschungsmodul Maximilian Schweiger
Dieses Repository enthält die Ergebnisse des Forschungsmoduls Mechatronik von Maximilian Schweiger vom SoSe 25.
Fragen gerne an: schweiger.maximilian@t-online.de

# Inhalt
- `/Daten`: Testdaten, auf denen Earth Mover's Distance berechnet werden kann
- `/docs`: kurze Einführung in CUDA
- `/Recherche`
- `/src`: Code 
    - `cuda_test.jl`: Zum Testen, ob CUDA korrekt konfiguriert wurde.
    - `helpers.jl`: Hilfsfunktion zum Laden der Daten aus einer CSV-Datei
    - `earth_movers_distance.jl`: CPU- und GPU-Implementierungen zur Berechnung der Earth Movers Distance
    - `test.jl`: Testdatei, mit der der Algorithmus getestet, geprofiled und gebenchmarkt werden kann

# Schnittstellen aus `earth_movers_distance.jl`
- `emd_gpu(set1, set2) -> (assignment, cost)`: GPU-Implementierung (basierend auf der Implementierung aus https://github.com/paclopes/HungarianGPU)
- `emd_cpu(set1, set2) -> (assignment, cost)`: CPU-Implementierung, die das [Hungarian-Module](https://github.com/Gnimuc/Hungarian.jl) verwendet