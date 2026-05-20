"""
sandbox.py - Security guard
Validates every path before any file operation.
Nothing runs without passing through here first.
"""

from pathlib import Path
from config import ALLOWED_FOLDERS, FORBIDDEN_NAMES


class SandboxViolation(Exception):
    """Raised when the system tries to access a path outside allowed folders."""
    pass


class Sandbox:

    def __init__(self, allowed_folders: list = None):
        self.allowed = [
            Path(f).resolve() for f in (allowed_folders or ALLOWED_FOLDERS)
        ]

    # ----------------------------------------
    # Main check: is this path allowed?
    # ----------------------------------------
    def is_allowed(self, path) -> bool:
        target = Path(path).resolve()

        # Check for forbidden names in any part of the path
        for part in target.parts:
            if part in FORBIDDEN_NAMES:
                return False

        # Check for forbidden extensions
        from config import FORBIDDEN_EXTENSIONS
        if target.suffix.lower() in FORBIDDEN_EXTENSIONS:
            return False

        # Check that the path is inside at least one allowed folder
        for allowed in self.allowed:
            try:
                target.relative_to(allowed)
                return True
            except ValueError:
                continue

        return False

    # ----------------------------------------
    # Validate with clear error
    # ----------------------------------------
    def validate(self, path, operation: str = "access"):
        target = Path(path).resolve()

        if not self.is_allowed(target):
            raise SandboxViolation(
                f"[BLOCKED] Operation '{operation}' denied on:\n"
                f"   {target}\n"
                f"   Path is outside allowed folders."
            )
        return target

    # ----------------------------------------
    # Check multiple paths at once
    # ----------------------------------------
    def validate_many(self, paths: list, operation: str = "access"):
        """Validate a list of paths at once"""
        return [self.validate(p, operation) for p in paths]
    # ----------------------------------------
    # Add an allowed folder at runtime
    # ----------------------------------------
    def add_allowed_folder(self, folder):
        path = Path(folder).resolve()
        if path not in self.allowed:
            self.allowed.append(path)
            print(f"[+] Added allowed folder: {path}")

    # ----------------------------------------
    # List currently allowed folders
    # ----------------------------------------
    def list_allowed(self):
        print("\nCurrently allowed folders:")
        for f in self.allowed:
            print(f"  OK: {f}")


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists

    ensure_sandbox_exists()
    sb = Sandbox()
    sb.list_allowed()

    # Test 1: allowed path
    test_path = DEFAULT_SANDBOX / "test.txt"
    print(f"\n[TEST 1] {test_path}")
    print(f"  Allowed? {sb.is_allowed(test_path)}")

    # Test 2: path outside sandbox
    forbidden_path = Path("C:/Windows/System32/test.txt")
    print(f"\n[TEST 2] {forbidden_path}")
    print(f"  Allowed? {sb.is_allowed(forbidden_path)}")

    # Test 3: validate raises error
    print(f"\n[TEST 3] validate on forbidden path:")
    try:
        sb.validate(forbidden_path, "delete")
    except SandboxViolation as e:
        print(e)