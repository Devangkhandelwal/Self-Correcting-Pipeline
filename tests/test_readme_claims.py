"""The README states numbers derived from the code. This recomputes them.

Every stale figure this project has shipped had the same shape: a fact
derived from the code, copied into prose, with nothing to recompute it. A
hand-written "242 passing" badge was replaced by a live CI badge for that
reason; a "432 patches" claim survived three README rewrites while the real
number was 144, because the only test covering it asserted `>= 100`.

So these tests assert the *rendered sentence*, not a constant: each one
recomputes the fact from the code and then requires the README to say it.
A floor like `>= 100` is deliberately avoided -- it is what let 432 rot.

When one fails, the code is right and the prose is stale: fix the README
(and `sandbox.py`'s header comment, which quotes the same figures).

Not covered here, by design:
  * the test count and suite result -- the CI badge reports those live, and
    reintroducing a written count is the thing the badge exists to prevent;
  * the latency table -- wall-clock timings are a property of the machine
    that measured them, so pinning them in CI would only buy flakes.
"""

import ast
import io
import os
import re

import pytest

from src.ingestion.dedup import DEFAULT_CAPACITY
from src.ingestion.injector import ANOMALY_CLASSES
from src.ingestion.pipeline_registry import registry
from src.layer2_diagnostician.agent import DiagnosticReport
from src.layer3_patcher.generator import STRATEGIES, PatchGenerator
from src.layer3_patcher.sandbox import ALLOWED_NODES

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with io.open(os.path.join(_ROOT, name), encoding="utf-8") as handle:
        return handle.read()


@pytest.fixture(scope="module")
def readme():
    """The README as one line.

    Prose wraps, and a claim may straddle a line break, so every phrase
    below is matched against whitespace-collapsed text. A test that broke
    purely because a sentence rewrapped would be noise, and noise is what
    gets a check disabled.
    """
    return re.sub(r"\s+", " ", _read("README.md"))


@pytest.fixture(scope="module")
def generated_patches():
    """Every patch the generator can emit, as source strings.

    Mirrors the enumeration in test_sandbox_security.py. Kept in step with
    it on purpose: if the generator's surface grows, both counts move.
    """
    generator = PatchGenerator()
    sources = []

    for pipeline_id in registry.pipeline_ids():
        pipeline = registry.require_pipeline(pipeline_id)
        aliases = {a: c for c, a in pipeline.field_renames.items()}
        payload = pipeline.fetch_clean_sample()
        drifted = dict(payload)
        for canonical, alias in list(pipeline.field_renames.items())[:2]:
            if canonical in drifted:
                drifted[alias] = drifted.pop(canonical)

        for category in ANOMALY_CLASSES:
            for attempt in range(1, len(STRATEGIES) + 1):
                for observed in (payload, drifted):
                    report = DiagnosticReport(
                        cause="probe",
                        affected_field=next(iter(pipeline.expected_schema)),
                        anomaly_category=category,
                        expected_type="float",
                        actual_type="str",
                        found_replacement_key=next(iter(aliases), None),
                        suggested_fix="probe",
                    )
                    sources.append(
                        generator.generate_patch(
                            report,
                            schema_spec=pipeline.get_schema_spec(),
                            valid_ranges=pipeline.valid_ranges,
                            observed_payload=observed,
                            feedback_context="prior failure",
                            attempt=attempt,
                            pipeline_id=pipeline_id,
                            known_aliases=aliases,
                        )
                    )
    return sources


def test_patch_count_claim(readme, generated_patches):
    """The README quotes the number of patches the generator can emit."""
    count = len(generated_patches)
    stated = re.findall(r"\b(\d+) patches\b", readme)
    assert stated, "README no longer states a patch count"
    wrong = sorted({n for n in stated if int(n) != count})
    assert not wrong, (
        "README claims %s patches; the generator emits %d. "
        "Update README.md and the header comment in "
        "src/layer3_patcher/sandbox.py." % (" and ".join(wrong), count)
    )


def test_node_types_used_claim(readme, generated_patches):
    """The README quotes how many distinct node types those patches use."""
    used = set()
    for source in generated_patches:
        for node in ast.walk(ast.parse(source)):
            used.add(type(node).__name__)

    assert not used - ALLOWED_NODES, (
        "generated patches use node types the allowlist rejects: %s"
        % sorted(used - ALLOWED_NODES)
    )
    assert "%d distinct node types" % len(used) in readme, (
        "README should say %d distinct node types" % len(used)
    )
    assert "permits %d" % len(ALLOWED_NODES) in readme, (
        "README should say the allowlist permits %d" % len(ALLOWED_NODES)
    )


def test_healing_coverage_claim(readme):
    """The README quotes the pipeline x anomaly matrix it heals."""
    pipelines = len(registry.pipeline_ids())
    classes = len(ANOMALY_CLASSES)
    assert (
        "All %d combinations of %d pipelines \u00d7 %d anomaly classes"
        % (pipelines * classes, pipelines, classes)
        in readme
    ), "README's healing-coverage matrix no longer matches the registry"


def test_declared_rename_count_claim(readme):
    """The README quotes how many renames the registry declares."""
    total = sum(
        len(registry.require_pipeline(p).field_renames)
        for p in registry.pipeline_ids()
    )
    assert "all %d renames the registry declares" % total in readme, (
        "README should say all %d renames" % total
    )


def test_dedup_capacity_claim(readme):
    """The README quotes the tracker's fingerprint capacity, twice."""
    occurrences = readme.count(str(DEFAULT_CAPACITY))
    assert occurrences >= 2, (
        "README should state the dedup capacity of %d where it describes "
        "DEFAULT_CAPACITY and the duplicate-detection limitation"
        % DEFAULT_CAPACITY
    )
