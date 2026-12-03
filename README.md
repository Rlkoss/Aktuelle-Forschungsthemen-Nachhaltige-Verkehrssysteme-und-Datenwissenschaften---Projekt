# Aktuelle-Forschungsthemen-Nachhaltige-Verkehrssysteme-und-Datenwissenschaften---Projekt
Projekt

## Verspätungskaskaden im Bahnnetz

**Forschungsfrage (1. Entwurf):** Wie breiten sich Verspätungen im deutschen
Bahnnetz aus, und welche Bahnhöfe wirken als Verstärker oder als Puffer?

**Daten:** [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data)
(Deutsche Bahn, CC BY 4.0), zunächst ein Monat, nur ICE und IC.

### Aufbau
- `scripts/prepare_data.py`: lädt die Daten und berechnet die Kennzahlen
- `index.qmd`: Inhalt der Website
- `.github/workflows/publish.yml`: baut die Website bei jedem Push

### Website
GitHub lädt die Daten, wertet sie aus und baut die Website (Tab **Actions**).
Veröffentlicht wird nur vom Branch `main`. Dafür einmalig unter
**Settings > Pages > Source** den Eintrag **GitHub Actions** wählen.
Bei einem privaten Repository ist dafür ein bezahlter GitHub-Plan nötig.

Den Datenmonat ändert man in `.github/workflows/publish.yml` (`DATA_MONTH`).

### Lokal ausführen (optional)
Python und [Quarto](https://quarto.org/docs/get-started/) installieren, dann:

    pip install -r requirements.txt
    python scripts/prepare_data.py 2026-10
    quarto preview
