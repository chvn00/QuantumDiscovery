"""Saves the user's IBM Quantum API key on this computer with IBM's own function. The key is typed here, hidden, and is never printed or logged."""
import getpass
from qiskit_ibm_runtime import QiskitRuntimeService

key = getpass.getpass("Paste the IBM API key and press Enter (nothing is shown on the screen): ").strip()
if len(key) < 30: raise SystemExit("That does not look like a complete key. Nothing was saved.")
try: QiskitRuntimeService.save_account(token=key, channel="ibm_quantum_platform", set_as_default=True, overwrite=True)
except Exception as e: raise SystemExit(f"The account could not be saved ({type(e).__name__}).")
print("Account saved on this computer.")
