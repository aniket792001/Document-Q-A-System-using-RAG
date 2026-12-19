"""Standard medical billing & NCCI integrity rules for cross-checking against policy RAG."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from src.schemas.audit import DiscrepancyType, Severity
from src.schemas.bill import (
    BillLineItem,
    ClaimStatus,
    ExtractedMedicalBill,
    NetworkStatus,
)

# Emergency Department evaluation & management CPT codes covered under Prudent Layperson Standard
EMERGENCY_CPT_CODES: frozenset[str] = frozenset({"99281", "99282", "99283", "99284", "99285"})

# Modifiers that legitimately distinguish same-day repeat procedures
DISTINCT_REPEAT_MODIFIERS: frozenset[str] = frozenset({"59", "76", "77", "91", "XE", "XP", "XS", "XU"})

# Common NCCI component -> comprehensive parent CPT bundling pairs
NCCI_BUNDLING_PAIRS: dict[str, tuple[frozenset[str], str]] = {
    "36415": (
        frozenset({"80048", "80050", "80053", "80061", "85025", "85027"}),
        "Routine venipuncture (CPT 36415) is bundled into laboratory panel services performed on the same date of service.",
    ),
}


@dataclass(frozen=True, slots=True)
class BillingIssueCandidate:
    """Deterministic billing discrepancy candidate awaiting RAG policy verification."""

    finding_id: str
    line_numbers: list[int]
    cpt_codes: list[str]
    discrepancy_type: DiscrepancyType
    severity: Severity
    billed_amount: float
    expected_patient_liability: float
    disputed_amount: float
    summary: str
    billing_rule_rationale: str
    rag_query: str
    keywords: list[str]


def detect_billing_candidates(bill: ExtractedMedicalBill) -> list[BillingIssueCandidate]:
    """Inspect extracted line items for denials, duplicates, bundling, and overcharges."""
    candidates: list[BillingIssueCandidate] = []
    idx = 1

    # 1. Wrongful Emergency Denial / Preauthorization Error
    for item in bill.line_items:
        is_er_visit = (
            item.cpt_code in EMERGENCY_CPT_CODES
            or (item.place_of_service and "emergency" in item.place_of_service.lower())
        )
        denial_text = (item.denial_reason or "").lower()
        if item.claim_status == ClaimStatus.DENIED and is_er_visit:
            candidates.append(
                BillingIssueCandidate(
                    finding_id=f"FIND-{idx:03d}",
                    line_numbers=[item.line_number],
                    cpt_codes=[item.cpt_code],
                    discrepancy_type=DiscrepancyType.WRONGFUL_DENIAL,
                    severity=Severity.HIGH,
                    billed_amount=item.billed_amount,
                    expected_patient_liability=0.0,
                    disputed_amount=round(
                        item.patient_responsibility if item.patient_responsibility > 0 else item.billed_amount,
                        2,
                    ),
                    summary=(
                        f"Line {item.line_number} (CPT {item.cpt_code}): Emergency department visit "
                        f"for ICD-10 {', '.join(item.icd10_codes) or 'acute symptoms'} was wrongfully denied "
                        f"({item.denial_reason or 'authorization missing'})."
                    ),
                    billing_rule_rationale=(
                        "Emergency services are governed by the Prudent Layperson Standard and cannot "
                        "be denied solely for lack of prior authorization."
                    ),
                    rag_query="emergency services prior authorization prudent layperson standard coverage denied",
                    keywords=["emergency", "prior authorization", "prudent", "layperson", item.cpt_code],
                )
            )
            idx += 1
        elif item.claim_status == ClaimStatus.DENIED and "prior auth" in denial_text:
            candidates.append(
                BillingIssueCandidate(
                    finding_id=f"FIND-{idx:03d}",
                    line_numbers=[item.line_number],
                    cpt_codes=[item.cpt_code],
                    discrepancy_type=DiscrepancyType.PREAUTH_ERROR,
                    severity=Severity.HIGH,
                    billed_amount=item.billed_amount,
                    expected_patient_liability=0.0,
                    disputed_amount=round(
                        item.patient_responsibility if item.patient_responsibility > 0 else item.billed_amount,
                        2,
                    ),
                    summary=(
                        f"Line {item.line_number} (CPT {item.cpt_code}): Claim denied for prior "
                        f"authorization ({item.denial_reason})."
                    ),
                    billing_rule_rationale=(
                        "Denials citing missing prior authorization must align with explicit policy "
                        "prior authorization schedule and medical necessity exceptions."
                    ),
                    rag_query=f"prior authorization coverage medical necessity {item.cpt_code} {item.description}",
                    keywords=["prior authorization", "medical necessity", item.cpt_code],
                )
            )
            idx += 1

    # 2. Duplicate CPT charges on the same service date without distinct modifiers
    by_date_cpt: dict[tuple[str, str], list[BillLineItem]] = defaultdict(list)
    for item in bill.line_items:
        by_date_cpt[(item.service_date.isoformat(), item.cpt_code)].append(item)

    # Track lines already disputed in full (duplicate copies / unbundled components)
    # so we never double-count the same line as an in-network rate violation.
    fully_disputed_lines: set[int] = set()

    for (svc_date, cpt), group in by_date_cpt.items():
        if len(group) <= 1:
            continue
        unmodified = [
            it for it in group if not (set(it.modifiers) & DISTINCT_REPEAT_MODIFIERS)
        ]
        if len(unmodified) > 1:
            dup_lines = unmodified[1:]
            fully_disputed_lines.update(it.line_number for it in dup_lines)
            dup_amount = round(sum(it.billed_amount for it in dup_lines), 2)
            candidates.append(
                BillingIssueCandidate(
                    finding_id=f"FIND-{idx:03d}",
                    line_numbers=[it.line_number for it in unmodified],
                    cpt_codes=[cpt],
                    discrepancy_type=DiscrepancyType.DUPLICATE_CHARGE,
                    severity=Severity.HIGH,
                    billed_amount=round(sum(it.billed_amount for it in unmodified), 2),
                    expected_patient_liability=0.0,
                    disputed_amount=dup_amount,
                    summary=(
                        f"Lines {[it.line_number for it in unmodified]} (CPT {cpt}): Identical procedure "
                        f"billed {len(unmodified)} times on {svc_date} without distinct repeat modifier (59/76/77/91)."
                    ),
                    billing_rule_rationale=(
                        "Duplicate charges for the same CPT code on the same date of service without "
                        "a valid distinct-service modifier are non-compensable billing errors."
                    ),
                    rag_query="duplicate charges identical CPT same date of service modifier 59 76 non-billable",
                    keywords=["duplicate", "identical", "modifier", "same date", cpt],
                )
            )
            idx += 1

    # 3. NCCI Unbundling checks on same date of service
    cpts_by_date: dict[str, set[str]] = defaultdict(set)
    for item in bill.line_items:
        cpts_by_date[item.service_date.isoformat()].add(item.cpt_code)

    for item in bill.line_items:
        if item.cpt_code in NCCI_BUNDLING_PAIRS:
            parent_codes, rationale = NCCI_BUNDLING_PAIRS[item.cpt_code]
            same_day_cpts = cpts_by_date[item.service_date.isoformat()]
            matched_parents = sorted(same_day_cpts & parent_codes)
            if matched_parents and not (set(item.modifiers) & DISTINCT_REPEAT_MODIFIERS):
                fully_disputed_lines.add(item.line_number)
                candidates.append(
                    BillingIssueCandidate(
                        finding_id=f"FIND-{idx:03d}",
                        line_numbers=[item.line_number],
                        cpt_codes=[item.cpt_code, *matched_parents],
                        discrepancy_type=DiscrepancyType.UNBUNDLING,
                        severity=Severity.MEDIUM,
                        billed_amount=item.billed_amount,
                        expected_patient_liability=0.0,
                        disputed_amount=round(item.billed_amount, 2),
                        summary=(
                            f"Line {item.line_number} (CPT {item.cpt_code}): Component service billed "
                            f"separately alongside comprehensive panel CPT {', '.join(matched_parents)} on {item.service_date}."
                        ),
                        billing_rule_rationale=rationale,
                        rag_query="unbundling NCCI bundling venipuncture 36415 laboratory panel component separately",
                        keywords=["bundling", "unbundling", "venipuncture", "ncci", item.cpt_code],
                    )
                )
                idx += 1

    # 4. In-Network Rate Cap / Balance Billing Violations & Arithmetic Overcharges
    for item in bill.line_items:
        if item.line_number in fully_disputed_lines:
            continue
        # Arithmetic overcharge check: units * unit_charge != billed_amount
        if item.unit_charge is not None:
            expected_total = round(item.units * item.unit_charge, 2)
            if item.billed_amount > expected_total + 0.01:
                overage = round(item.billed_amount - expected_total, 2)
                candidates.append(
                    BillingIssueCandidate(
                        finding_id=f"FIND-{idx:03d}",
                        line_numbers=[item.line_number],
                        cpt_codes=[item.cpt_code],
                        discrepancy_type=DiscrepancyType.OVERCHARGE,
                        severity=Severity.HIGH,
                        billed_amount=item.billed_amount,
                        expected_patient_liability=expected_total,
                        disputed_amount=overage,
                        summary=(
                            f"Line {item.line_number} (CPT {item.cpt_code}): Billed ${item.billed_amount:,.2f} "
                            f"exceeds {item.units} x ${item.unit_charge:,.2f} (${expected_total:,.2f})."
                        ),
                        billing_rule_rationale="Line item total exceeds unit quantity multiplied by unit rate.",
                        rag_query="billing integrity accurate unit charge rate overcharge member liability",
                        keywords=["overcharge", "billed", "rate", item.cpt_code],
                    )
                )
                idx += 1

        # In-network balance billing above contracted allowed amount
        if (
            item.network_status == NetworkStatus.IN_NETWORK
            and item.allowed_amount is not None
            and item.allowed_amount > 0.0
            and item.patient_responsibility > item.allowed_amount + 0.01
            and item.claim_status != ClaimStatus.DENIED
        ):
            expected_liability = max(0.0, round(item.allowed_amount - item.insurance_paid, 2))
            disputed = round(item.patient_responsibility - expected_liability, 2)
            if disputed > 0.01:
                candidates.append(
                    BillingIssueCandidate(
                        finding_id=f"FIND-{idx:03d}",
                        line_numbers=[item.line_number],
                        cpt_codes=[item.cpt_code],
                        discrepancy_type=DiscrepancyType.IN_NETWORK_RATE_VIOLATION,
                        severity=Severity.HIGH,
                        billed_amount=item.billed_amount,
                        expected_patient_liability=expected_liability,
                        disputed_amount=disputed,
                        summary=(
                            f"Line {item.line_number} (CPT {item.cpt_code}): In-network provider billed "
                            f"${item.billed_amount:,.2f} and passed ${item.patient_responsibility:,.2f} "
                            f"to patient, exceeding contracted allowed amount (${item.allowed_amount:,.2f})."
                        ),
                        billing_rule_rationale=(
                            "In-network providers must accept the contracted allowed amount as payment in full "
                            "and may not balance-bill the member for the contractual write-off."
                        ),
                        rag_query="in-network contracted allowed amount balance billing rate cap member liability",
                        keywords=["in-network", "allowed amount", "balance", "contracted", item.cpt_code],
                    )
                )
                idx += 1

    return candidates
