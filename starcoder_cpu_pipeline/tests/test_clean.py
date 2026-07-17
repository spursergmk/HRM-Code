from hrm_code_data.clean import normalize_content, rejection_reason


CFG = {
    "min_bytes": 5,
    "max_bytes": 10000,
    "max_line_chars": 1000,
    "max_mean_line_chars": 300,
    "max_base64_line_ratio": 0.1,
    "rejected_path_fragments": ["/vendor/"],
    "rejected_suffixes": [".min.js"],
    "scan_secrets": True,
}


def test_normalize_newlines():
    assert normalize_content("\ufeffa\r\nb\r") == "a\nb\n"


def test_path_filter():
    assert rejection_reason("hello world\n", "pkg/vendor/x.py", CFG) == "rejected_path"


def test_secret_filter():
    text = "token = 'ghp_abcdefghijklmnopqrstuvwxyzABCDE123456'\n"
    assert rejection_reason(text, "x.py", CFG) == "suspected_secret"
