from swisspii.datasets.generator import DatasetEntity, DatasetSample


class GeneralizationBenchmark:
    """Held-out multilingual NER evaluation samples."""

    @staticmethod
    def _sample(
        sample_id: str,
        language: str,
        text: str,
        values: list[tuple[str, str]],
    ) -> DatasetSample:
        entities = []

        for label, value in values:
            start = text.index(value)
            end = start + len(value)

            entities.append(
                DatasetEntity(
                    label=label,
                    start=start,
                    end=end,
                )
            )

        return DatasetSample(
            id=sample_id,
            language=language,
            text=text,
            entities=tuple(sorted(entities, key=lambda entity: entity.start)),
        )

    def build(self) -> list[DatasetSample]:
        return [
            self._sample(
                "benchmark-fr-001",
                "fr",
                "Pour finaliser la demande, Marie Dupont doit "
                "envoyer une confirmation à Lausanne.",
                [
                    ("PERSON", "Marie Dupont"),
                    ("CITY", "Lausanne"),
                ],
            ),
            self._sample(
                "benchmark-fr-002",
                "fr",
                "Le contact électronique indiqué est "
                "synthetic.person81@example.invalid.",
                [
                    ("EMAIL", "synthetic.person81@example.invalid"),
                ],
            ),
            self._sample(
                "benchmark-fr-003",
                "fr",
                "Aucune donnée personnelle n'a été fournie.",
                [],
            ),
            self._sample(
                "benchmark-de-001",
                "de",
                "Nach der Prüfung erhielt Anna Keller eine Bestätigung aus Zürich.",
                [
                    ("PERSON", "Anna Keller"),
                    ("CITY", "Zürich"),
                ],
            ),
            self._sample(
                "benchmark-de-002",
                "de",
                "Die Nachricht wurde an synthetic.person82@example.invalid gesendet.",
                [
                    ("EMAIL", "synthetic.person82@example.invalid"),
                ],
            ),
            self._sample(
                "benchmark-de-003",
                "de",
                "Der Antrag enthält keine persönlichen Angaben.",
                [],
            ),
            self._sample(
                "benchmark-it-001",
                "it",
                "Durante la verifica, Luca Bianchi ha presentato i documenti a Lugano.",
                [
                    ("PERSON", "Luca Bianchi"),
                    ("CITY", "Lugano"),
                ],
            ),
            self._sample(
                "benchmark-it-002",
                "it",
                "Per informazioni scrivere a synthetic.person83@example.invalid.",
                [
                    ("EMAIL", "synthetic.person83@example.invalid"),
                ],
            ),
            self._sample(
                "benchmark-it-003",
                "it",
                "La richiesta è stata elaborata senza dati personali.",
                [],
            ),
        ]

    def build_v2(self) -> list[DatasetSample]:
        """Build challenging multilingual evaluation samples."""
        cases = [
            (
                "challenge-fr-001",
                "fr",
                "Le dossier de Claire Morel a été envoyé depuis Neuchâtel.",
                [
                    ("PERSON", "Claire Morel"),
                    ("CITY", "Neuchâtel"),
                ],
            ),
            (
                "challenge-fr-002",
                "fr",
                "Le mot Lausanne apparaît dans le titre du document.",
                [],
            ),
            (
                "challenge-fr-003",
                "fr",
                "Contact: claire.morel@example.invalid; dossier clos.",
                [
                    ("EMAIL", "claire.morel@example.invalid"),
                ],
            ),
            (
                "challenge-de-001",
                "de",
                "Die Unterlagen von Markus Frei wurden in Winterthur geprüft.",
                [
                    ("PERSON", "Markus Frei"),
                    ("CITY", "Winterthur"),
                ],
            ),
            (
                "challenge-de-002",
                "de",
                "Das Wort Zürich steht nur als Beispiel im Formular.",
                [],
            ),
            (
                "challenge-de-003",
                "de",
                "Kontaktadresse: markus.frei@example.invalid.",
                [
                    ("EMAIL", "markus.frei@example.invalid"),
                ],
            ),
            (
                "challenge-it-001",
                "it",
                "La pratica di Giulia Bernasconi è stata registrata a Bellinzona.",
                [
                    ("PERSON", "Giulia Bernasconi"),
                    ("CITY", "Bellinzona"),
                ],
            ),
            (
                "challenge-it-002",
                "it",
                "La parola Lugano compare soltanto come esempio.",
                [],
            ),
            (
                "challenge-it-003",
                "it",
                "Recapito: giulia.bernasconi@example.invalid.",
                [
                    ("EMAIL", "giulia.bernasconi@example.invalid"),
                ],
            ),
        ]

        return [
            self._sample(sample_id, language, text, values)
            for sample_id, language, text, values in cases
        ]
