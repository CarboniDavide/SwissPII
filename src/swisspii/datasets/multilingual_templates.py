from swisspii.datasets.comprehensive_templates import ComprehensiveTemplateRegistry
from swisspii.datasets.template_registry import TextTemplate


class MultilingualTemplateRegistry(ComprehensiveTemplateRegistry):
    """Templates for the four-language v0.3 dataset."""

    TEMPLATES = ComprehensiveTemplateRegistry.TEMPLATES + (
        TextTemplate(
            "fr-v6-email", "fr", "contact", "Contact: {EMAIL} pour {PERSON} ici."
        ),
        TextTemplate("fr-v6-ahv", "fr", "admin", "AVS de {PERSON}: {AHV_AVS} ici."),
        TextTemplate(
            "de-v6-email", "de", "contact", "Kontakt: {EMAIL} für {PERSON} hier."
        ),
        TextTemplate("de-v6-ahv", "de", "admin", "AHV von {PERSON}: {AHV_AVS} hier."),
        TextTemplate("de-v6-uid", "de", "admin", "UID von {PERSON}: {UID} hier."),
        TextTemplate(
            "it-v6-email", "it", "contact", "Contatto: {EMAIL} per {PERSON} qui."
        ),
        TextTemplate("it-v6-ahv", "it", "admin", "AVS di {PERSON}: {AHV_AVS} qui."),
        TextTemplate("it-v6-uid", "it", "admin", "UID di {PERSON}: {UID} qui."),
        TextTemplate(
            "en-v6-contact",
            "en",
            "contact",
            "Contact {PERSON} at {EMAIL} about the application.",
        ),
        TextTemplate(
            "en-v6-location",
            "en",
            "address",
            "{PERSON} lives at {STREET}, {POSTAL_CODE} {CITY} in this record.",
        ),
        TextTemplate(
            "en-v6-address",
            "en",
            "address",
            "The complete address for {PERSON} is {ADDRESS} in this record.",
        ),
        TextTemplate(
            "en-v6-phone",
            "en",
            "contact",
            "The telephone number for {PERSON} is {PHONE} in this record.",
        ),
        TextTemplate(
            "en-v6-ahv",
            "en",
            "admin",
            "The AHV number for {PERSON} is {AHV_AVS} in this record.",
        ),
        TextTemplate(
            "en-v6-uid",
            "en",
            "admin",
            "The company UID for {PERSON} is {UID} in this record.",
        ),
        TextTemplate(
            "en-v6-iban",
            "en",
            "admin",
            "{PERSON} uses IBAN {IBAN} in canton {CANTON} for this record.",
        ),
        TextTemplate(
            "en-v6-org",
            "en",
            "employment",
            "{PERSON} works for {ORGANIZATION} in {CITY} on this record.",
        ),
        TextTemplate(
            "en-v6-date",
            "en",
            "admin",
            "The application for {PERSON} was received on {DATE} in this record.",
        ),
    )
