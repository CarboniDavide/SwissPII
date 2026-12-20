from swisspii.datasets.template_registry import (
    TemplateRegistry,
    TextTemplate,
)


class ExtendedTemplateRegistry(TemplateRegistry):
    """Extended Swiss multilingual NER template registry."""

    TEMPLATES = TemplateRegistry.TEMPLATES + (
        # French
        TextTemplate(
            "fr-email-002",
            "fr",
            "correspondence",
            "Veuillez contacter {PERSON} à {EMAIL}.",
        ),
        TextTemplate(
            "fr-admin-002",
            "fr",
            "administrative",
            "Le numéro AVS de {PERSON} est {AHV_AVS}.",
        ),
        TextTemplate(
            "fr-negative-001",
            "fr",
            "negative",
            "Le dossier a été transmis au service compétent.",
        ),
        # German
        TextTemplate(
            "de-email-002",
            "de",
            "correspondence",
            "Bitte kontaktieren Sie {PERSON} unter {EMAIL}.",
        ),
        TextTemplate(
            "de-admin-002",
            "de",
            "administrative",
            "Die AHV-Nummer von {PERSON} lautet {AHV_AVS}.",
        ),
        TextTemplate(
            "de-negative-001",
            "de",
            "negative",
            "Die Unterlagen wurden erfolgreich bearbeitet.",
        ),
        # Italian
        TextTemplate(
            "it-email-002",
            "it",
            "correspondence",
            "Contattare {PERSON} all'indirizzo {EMAIL}.",
        ),
        TextTemplate(
            "it-admin-002",
            "it",
            "administrative",
            "Il numero AVS di {PERSON} è {AHV_AVS}.",
        ),
        TextTemplate(
            "it-negative-001",
            "it",
            "negative",
            "La documentazione è stata ricevuta correttamente.",
        ),
    )
