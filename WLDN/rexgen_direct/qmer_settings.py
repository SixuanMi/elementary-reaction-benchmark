"""Constants for the 20261104 query-cold no-strict-spectators split."""
QMER_RDKIT_VERSION = "2026.03.1"
# Train and validation require up to 15 bond edits, test up to 14.
QMER_MAX_BOND_EDITS = 15


def check_rdkit_version() -> None:
    from rdkit import rdBase
    if rdBase.rdkitVersion != QMER_RDKIT_VERSION:
        raise RuntimeError(f"QMER-7 requires RDKit {QMER_RDKIT_VERSION}, found {rdBase.rdkitVersion}")
