from swisspii.datasets.template_registry import TemplateRegistry, TextTemplate


class ComprehensiveTemplateRegistry(TemplateRegistry):
    """Multilingual templates for expanded Swiss PII categories."""

    TEMPLATES = TemplateRegistry.TEMPLATES + (
        TextTemplate(
            "fr-contact-002",
            "fr",
            "correspondence",
            "{PERSON}, domicilié {STREET} {POSTAL_CODE} {CITY}, peut être joint au {PHONE} pour ce dossier.",
        ),
        TextTemplate(
            "fr-admin-003",
            "fr",
            "administrative",
            "{PERSON} utilise l'IBAN {IBAN} pour le canton {CANTON} dans ce dossier.",
        ),
        TextTemplate(
            "fr-date-001",
            "fr",
            "administrative",
            "La demande de {PERSON} a été reçue le {DATE} dans ce dossier.",
        ),
        TextTemplate(
            "fr-org-001",
            "fr",
            "professional",
            "{PERSON} travaille pour {ORGANIZATION} à {CITY} dans ce dossier.",
        ),
        TextTemplate(
            "de-contact-002",
            "de",
            "correspondence",
            "{PERSON}, wohnhaft an der {STREET} {POSTAL_CODE} {CITY}, ist unter {PHONE} für dieses Dossier erreichbar.",
        ),
        TextTemplate(
            "de-admin-003",
            "de",
            "administrative",
            "{PERSON} verwendet die IBAN {IBAN} für den Kanton {CANTON} in dieser Akte.",
        ),
        TextTemplate(
            "de-date-001",
            "de",
            "administrative",
            "Der Antrag von {PERSON} wurde am {DATE} in dieser Akte eingereicht.",
        ),
        TextTemplate(
            "de-org-001",
            "de",
            "professional",
            "{PERSON} arbeitet für {ORGANIZATION} in {CITY} in dieser Akte.",
        ),
        TextTemplate(
            "it-contact-002",
            "it",
            "correspondence",
            "{PERSON}, residente in {STREET} {POSTAL_CODE} {CITY}, è reperibile allo {PHONE} per questo fascicolo.",
        ),
        TextTemplate(
            "it-admin-003",
            "it",
            "administrative",
            "{PERSON} utilizza l'IBAN {IBAN} per il cantone {CANTON} nel fascicolo.",
        ),
        TextTemplate(
            "it-date-001",
            "it",
            "administrative",
            "La richiesta di {PERSON} è stata ricevuta il {DATE} nel fascicolo.",
        ),
        TextTemplate(
            "it-org-001",
            "it",
            "professional",
            "{PERSON} lavora presso {ORGANIZATION} a {CITY} nel fascicolo.",
        ),
        TextTemplate(
            "fr-address-001",
            "fr",
            "administrative",
            "Adresse complète de {PERSON}: {ADDRESS}.",
        ),
        TextTemplate(
            "fr-uid-001",
            "fr",
            "administrative",
            "L'identifiant entreprise de {PERSON} est {UID} dans ce dossier.",
        ),
        TextTemplate(
            "de-address-001",
            "de",
            "administrative",
            "Vollständige Adresse von {PERSON}: {ADDRESS}.",
        ),
        TextTemplate(
            "it-address-001",
            "it",
            "administrative",
            "Indirizzo completo di {PERSON}: {ADDRESS}.",
        ),
    )
