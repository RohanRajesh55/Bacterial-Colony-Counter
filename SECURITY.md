# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.0.x` (`main`) | Yes |
| `< 1.0.0` | No |

## Reporting a Vulnerability

Please **do not open public GitHub Issues** for suspected security vulnerabilities.

Instead, report vulnerabilities privately through GitHub:
1. Open the repository **Security** tab -> **Advisories** -> **Report a vulnerability**:
   `https://github.com/RohanRajesh55/Bacterial-Colony-Counter/security/advisories/new`
2. Include a clear description, affected file paths or endpoints, reproduction steps, and potential impact.

Maintainers aim to acknowledge reports within 72 hours and provide a remediation plan or patch release once reproduced.

## Deployment Security Checklist

If you self-host the FastAPI backend and Web/Mobile UI:

- Set a strong `ADMIN_PASSWORD` only if you intentionally expose `/api/admin/*`; leaving it unset disables admin login (`503`).
- Configure `CORS_ORIGINS` explicitly to your deployed frontend origins rather than `"*"` in production.
- Keep `DEBUG=false` in production environments.
- Never commit `.env` files, database dumps (`*.db`), private keys, or unvetted binary model checkpoints.
- Validate any custom `.pt` / `.pth` model weights from trusted sources only.
