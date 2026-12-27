from billbuddy.validate import validate

def _flags(d):
    return {(lvl, fld) for lvl, fld, _ in validate(d)[1]}

def test_due_date_before_issue_date_is_an_error():
    assert ("error", "due_date") in _flags({"issue_date": "13 NOV 26", "due_date": "01 NOV 26"})

def test_after_due_amount_below_within_due_is_an_error():
    assert ("error", "amount_after_due_date") in _flags({"amount_within_due_date": "100", "amount_after_due_date": "90"})

def test_clean_values_have_no_errors():
    d = {"issue_date": "13 NOV 26", "due_date": "23 NOV 26", "amount_within_due_date": "1500",
         "amount_after_due_date": "1560", "units_consumed": "120", "reference_no": "01 12345 0000001X"}
    assert not [f for f in _flags(d) if f[0] == "error"]
