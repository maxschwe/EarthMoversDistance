# VSCode Tunnel

- Ermöglicht Arbeiten auf einer remoten Maschine (z.B. Compute Node auf Server innerhalb von SLURM) im Editor.
- Zeilenweises Ausführen von Code
- Slurm-Ressourcen sind zugänglich (slurm: https://slurm.schedmd.com/documentation.html)

## Anleitung

https://code.visualstudio.com/docs/remote/tunnels

### Step-by-step:
1. Anmelden auf Login-Node
   
        ssh schwmaxi@imech-192.informatik.uni-augsburg.de
  
2. Passwort ändern(beim ersten Mal)
   
       passwd schwmaxi

3. Daten kopieren über CLI:

        scp -r datei schwmaxi@imech-192.informatik.uni-augsburg.de:/home/schwmaxi/order/

alternativ über GUI

4. Interaktiven Slum-Job starten
        
        srun --job-name=tunnel --account=schwmaxi --partition=a30 --nodes=1 --mem=20G --ntasks-per-node=1 --cpus-per-task=3 --gres=gpu:a30:1 --time=4:00:00  --pty bash -i
        
5. VSCode CLI auf Remote installieren (funktioniert auch bei headless) -> haben wir schon erledigt

        curl -Lk 'https://code.visualstudio.com/sha/download?build=stable&os=cli-alpine-x64' --output vscode_cli.tar.gz

        tar -xf vscode_cli.tar.gz

6. Tunnel von Remote aus starten
        
        ./code tunnel

7. Authorisierung des Tunnels (Microsoft oder GitHub-Account)

        Den je nach Authorisierungsart erscheinenden Link in den Browser kopieren und mit Credentials authorisieren

        Dem Tunnel nach erfolgreicher Authorisierung auf Remote einen Namen zuweisen

8. Auf Arbeitsrechner VS Code öffnen

        Remote Tunnels Extension installieren

        Command: Remote Tunnels: Connect to Tunnel

        GitHub oder Microsoft Authentifzierung durchführen

        Tunnel mit dem vorher vergebenen Namen auswählen

9.  Drauf los coden