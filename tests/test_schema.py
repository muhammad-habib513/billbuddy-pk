from billbuddy.schema import normalize

def test_numbers_equal_by_value():
    assert normalize("amount_within_due_date", "Rs. 1,250.00") == normalize("amount_within_due_date", "1250")

def test_dates_are_compared_as_dates():
    assert normalize("due_date", "05 NOV 26") == normalize("due_date", "2026-11-05") == "2026-11-05"

def test_month_formats_match():
    assert normalize("billing_month", "NOV 2026") == normalize("billing_month", "Nov 26") == "2026-11"

def test_reference_compared_by_digits():
    assert normalize("reference_no", "01 12345 0000001X") == "01123450000001"

def test_empty_is_none():
    assert normalize("units_consumed", "") is None and normalize("units_consumed", None) is None
