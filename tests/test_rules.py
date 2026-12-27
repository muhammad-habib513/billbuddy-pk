"""Rule-based extractor tests on synthetic OCR text (made-up numbers, no OCR or model needed)."""
from billbuddy.rules import extract_rules

STANDARD = """BILL MONTH
NOV 2026
READING DATE   ISSUE DATE
09 NOV 26   13 NOV 26
DUE DATE
23 NOV 26
MF   PREVIOUS READING   PRESENT READING   UNITS
1   17260   17274   14
NOV 26 - 1234567 - 01 12345 0000001X - 90 - 23 NOV 26 - 94 - 26 NOV 26 - 6"""

ALT_LAYOUT = """LESCO   LAHORE ELECTRIC SUPPLY COMPANY
CUSTOMER ID   TARIFF   CONNECTION DATE   S. LOAD   ED@   BILL MONTH   Reading DATE   ISSUE DATE   DUE DATE
9999999   A-1a(01)   18 MAY 20   2   1.5%   JUL 2026   09 JUL 26   14 JUL 26   23 JUL 26
UNITS CONSUMED   109
PAYABLE WITHIN DUE DATE   1931   Upto 27/07/26   2011   After 27/07/26   2091
GOP TARIFF   10.540   X   100   13.010   X   9"""

JUMBLED = """BILLMONTH   JUN 2026   Reading DATEISSUE DATE   09 JUN 26   14 JUN 26   DUE DATE   22 JUN 26
UNITS CONSUMED   K   619.49   80
L.P.SURCHARGE   PAYABLE AFTER DUE DATE   PAYABLE WITHIN DUE DATE   SUBSIDIES   Upto 26/06/26   877   31   After 26/06/26   104.22   846   908   62
7.740   x   80"""

def test_caption_line_gives_month_reference_amounts_and_due_date():
    r = extract_rules(STANDARD)
    assert r["billing_month"] == "NOV 26"
    assert r["reference_no"] == "01 12345 0000001X"
    assert (r["amount_within_due_date"], r["amount_after_due_date"], r["due_date"]) == ("90", "94", "23 NOV 26")

def test_issue_date_is_second_date_after_reading_date():
    assert extract_rules(STANDARD)["issue_date"] == "13 NOV 26"

def test_units_from_present_minus_previous_reading():
    assert extract_rules(STANDARD)["units_consumed"] == "14"

def test_connection_date_is_not_taken_as_due_date():
    r = extract_rules(ALT_LAYOUT)
    assert r["due_date"] == "23 JUL 26" and r["issue_date"] == "14 JUL 26"

def test_units_from_gop_slab_lines():
    assert extract_rules(ALT_LAYOUT)["units_consumed"] == "109"

def test_within_amount_recovered_from_upto_amount_when_label_is_scrambled():
    r = extract_rules(JUMBLED)
    assert r["amount_after_due_date"] == "877" and r["amount_within_due_date"] == "846"
    assert r["units_consumed"] == "80"

def test_missing_text_gives_none_not_a_guess():
    r = extract_rules("nothing useful here")
    assert r["due_date"] is None and r["amount_within_due_date"] is None
