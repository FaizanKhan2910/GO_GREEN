import subprocess


def test_location_frontend_unit_scenarios() -> None:
    result = subprocess.run(["node", "tests/frontend/location.test.js"], check=False,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
