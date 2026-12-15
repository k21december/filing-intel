from ml.masking import mask


def test_masks_item_headers_and_titles():
    t = ("ITEM 2.02. RESULTS OF OPERATIONS AND FINANCIAL CONDITION.\nOn May 1 we reported...\n"
         "Items 2.02 and 9.01 are covered. Item 5.02(e) Departure of Directors or Certain Officers; "
         "Election of Directors. Item 9.01 Financial Statements and Exhibits")
    m = mask(t)
    for bad in ("2.02", "9.01", "5.02", "Results of Operations", "Departure of Directors",
                "Election of Directors", "Financial Statements and Exhibits"):
        assert bad.lower() not in m.lower(), (bad, m)
    assert "On May 1 we reported" in m


def test_mask_idempotent_and_keeps_other_numbers():
    t = "Item 7.01 Regulation FD Disclosure. Revenue rose 2.02% to $1.05 billion."
    m = mask(t)
    assert mask(m) == m
    assert "2.02%" in m and "$1.05" in m and "7.01" not in m


def test_curly_apostrophe_title():
    assert "Accountant" not in mask("Item 4.01 Changes in Registrant’s Certifying Accountant")
