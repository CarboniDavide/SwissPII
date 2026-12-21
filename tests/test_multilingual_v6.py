from swisspii.benchmarks.generalization import GeneralizationBenchmark
from swisspii.benchmarks.independence import BenchmarkIndependenceChecker
from swisspii.core.labels import EntityLabel
from swisspii.datasets.builder import SyntheticDatasetBuilder
from swisspii.datasets.validator import DatasetValidator


def test_v6_covers_each_label_in_each_language_and_is_reproducible():
    builder = SyntheticDatasetBuilder(seed=42)
    splits = builder.build_v6()
    assert splits == builder.build_v6()
    for samples in splits.values():
        DatasetValidator().validate_dataset(samples)
        for language in ("fr", "de", "it", "en"):
            language_samples = [
                sample for sample in samples if sample.language == language
            ]
            assert {
                entity.label
                for sample in language_samples
                for entity in sample.entities
            } == set(EntityLabel)
            assert any(not sample.entities for sample in language_samples)


def test_v6_split_isolation_and_challenge_text_independence():
    splits = SyntheticDatasetBuilder(seed=42).build_v6()
    persons = []
    texts = []
    for samples in splits.values():
        persons.append(
            {
                sample.text[entity.start : entity.end]
                for sample in samples
                for entity in sample.entities
                if entity.label == "PERSON"
            }
        )
        texts.append({sample.text for sample in samples})
    for i in range(len(persons)):
        for j in range(i + 1, len(persons)):
            assert not persons[i] & persons[j]
            assert not texts[i] & texts[j]
    benchmark = GeneralizationBenchmark().build_v4()
    DatasetValidator().validate_dataset(benchmark)
    for samples in splits.values():
        assert (
            BenchmarkIndependenceChecker().check(samples, benchmark)["exact_overlaps"]
            == 0
        )
