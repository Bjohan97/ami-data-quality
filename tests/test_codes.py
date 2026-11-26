from ami_dq import codes


def test_add_reason_appends_without_duplicates():
    r = codes.add_reason("", codes.OFF_GRID)
    assert r == codes.OFF_GRID
    r = codes.add_reason(r, codes.OUT_OF_WINDOW)
    assert r == f"{codes.OFF_GRID}|{codes.OUT_OF_WINDOW}"
    assert codes.add_reason(r, codes.OFF_GRID) == r
