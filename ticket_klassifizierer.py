# -*- coding: utf-8 -*-

# Importiert die 'pipeline'-Funktion aus der Transformers-Bibliothek.
# Die Pipeline ist ein High-Level-Werkzeug, das die Nutzung von Modellen vereinfacht.
from transformers import pipeline

def initialisiere_klassifikator():
    """
    Lädt und initialisiert die Zero-Shot-Klassifikations-Pipeline.
    Es wird ein Modell verwendet, das speziell für deutsche Texte optimiert ist.
    Das Modell wird beim ersten Ausführen automatisch heruntergeladen.
    """
    print("Initialisiere deutsches Klassifikationsmodell... (Dies kann beim ersten Mal einen Moment dauern)")
    
    # Wir verwenden ein verifiziertes Modell, das für deutsche Zero-Shot-Aufgaben trainiert wurde.
    klassifikator = pipeline(
        "zero-shot-classification",
        model="Sahajtomar/German_Zeroshot"
    )
    
    print("Modell erfolgreich geladen!")
    return klassifikator

def klassifiziere_anfragen(klassifikator, support_anfragen, kategorien):
    """
    Klassifiziert eine Liste von Support-Anfragen mit dem Zero-Shot-Modell.
    
    Args:
        klassifikator: Die initialisierte Klassifikations-Pipeline.
        support_anfragen (list): Eine Liste von Texten (Strings), die die Anfragen enthalten.
        kategorien (list): Eine Liste der möglichen Kategorien (Strings).
        
    Returns:
        list: Eine Liste von Dictionaries mit den Klassifikationsergebnissen.
    """
    print("\n--- Starte Klassifizierung der Anfragen ---\n")
    
    # Eine Hypothesen-Vorlage (Template) verbessert die Genauigkeit, indem sie dem Modell mehr Kontext gibt.
    vorlagen_satz = "Bei diesem Text geht es um {}."
    ergebnisse = klassifikator(support_anfragen, candidate_labels=kategorien, hypothesis_template=vorlagen_satz)
    
    return ergebnisse

def zeige_ergebnisse_an(support_anfragen, ergebnisse):
    """
    Stellt die Klassifikationsergebnisse lesbar in der Konsole dar.
    """
    for i, anfragen_text in enumerate(support_anfragen):
        ticket_ergebnis = ergebnisse[i]
        beste_kategorie = ticket_ergebnis['labels'][0]
        konfidenzwert = ticket_ergebnis['scores'][0]
        
        print(f"Anfrage: \"{anfragen_text}\"")
        print(f"  -> Vorgeschlagene Kategorie: {beste_kategorie} (Konfidenz: {konfidenzwert:.2%})")
        print("-" * 40)

# --- Hauptprogramm ---
if __name__ == "__main__":
    # 1. Definiere die möglichen Zielkategorien für unsere Tickets.
    DEFINIERTE_KATEGORIEN = [
        "Technisches Problem",
        "Frage zur Rechnung",
        "Allgemeine Produktanfrage"
    ]

    # 2. Eine Liste von Beispiel-Anfragen, die wir klassifizieren möchten.
    beispiel_anfragen = [
        "Hallo, mein Drucker funktioniert seit dem letzten Update nicht mehr.",
        "Ich habe eine Frage zu meiner letzten Rechnung. Der Betrag scheint zu hoch.",
        "Können Sie mir bitte Ihre Öffnungszeiten für nächste Woche mitteilen?",
        "My internet is not working, I can't connect.", # Englischer Text als Testfall
        "Ich würde gerne den Status meiner Bestellung wissen.",
        "Die Zahlung für die Abonnementgebühr ist fehlgeschlagen."
    ]

    # 3. Das Modell initialisieren
    mein_klassifikator = initialisiere_klassifikator()

    # 4. Die Anfragen klassifizieren
    klassifikations_ergebnisse = klassifiziere_anfragen(mein_klassifikator, beispiel_anfragen, DEFINIERTE_KATEGORIEN)

    # 5. Die Ergebnisse übersichtlich anzeigen
    zeige_ergebnisse_an(beispiel_anfragen, klassifikations_ergebnisse)