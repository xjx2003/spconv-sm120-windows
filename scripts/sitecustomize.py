"""Fix a Python 3.9 + OpenSSL 3.5 incompatibility that breaks every HTTPS client.

Symptom
-------
Every HTTPS request fails with one of::

    SSLError: [ASN1: NOT_ENOUGH_DATA] not enough data (_ssl.c:4192)
    SSLError(SSLCertVerificationError(1, "... unable to get local issuer certificate ..."))

so ``pip install`` cannot reach any index, ``requests`` and ``urllib`` fail too.

Cause
-----
``ssl.SSLContext._load_windows_store_certs()`` in Python 3.9 feeds the raw DER
bytes of every Windows root certificate into
``load_verify_locations(cadata=<bytes>)``.  OpenSSL 3.5 no longer accepts DER in
that code path and raises ``ASN1: NOT_ENOUGH_DATA`` for *every* certificate, so
``ssl.create_default_context()`` raises and everything built on it dies.

Fix
---
Replace that single private method with the newer CPython 3.13 logic, which
converts each certificate to PEM before loading it.  Trust semantics are
unchanged: the same Windows certificates are trusted, they are just encoded
correctly.

Install by copying this file to ``<env>/Lib/site-packages/sitecustomize.py`` and
delete it to revert.  ``install.ps1`` does this automatically when it detects the
broken context.
"""

import sys

if sys.platform == "win32":
    try:
        import ssl as _ssl

        def _load_windows_store_certs(self, storename, purpose):
            pems = []
            try:
                for cert, encoding, trust in _ssl.enum_certificates(storename):
                    # CA certs are never PKCS#7 encoded
                    if encoding != "x509_asn":
                        continue
                    if trust is not True and purpose.oid not in trust:
                        continue
                    try:
                        pems.append(_ssl.DER_cert_to_PEM_cert(cert))
                    except Exception:
                        continue
            except PermissionError:
                pass
            data = "".join(pems)
            if data:
                self.load_verify_locations(cadata=data)
            return data.encode()

        _ssl.SSLContext._load_windows_store_certs = _load_windows_store_certs
    except Exception:  # never break interpreter startup
        pass
