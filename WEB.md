# Web workspace (GitHub Pages)

Enable Settings → Pages → Deploy from a branch → main → /docs → Save.
Expected URL: https://gcasaldi.github.io/cell-study/

The site and source are public. The first visit creates a browser-local encrypted vault (PBKDF2-SHA256 600,000 iterations + AES-GCM-256). This is not server authentication. Credentials are chosen at initialization and never committed. The vault is specific to the browser/origin; clearing browser storage deletes it. Encrypted export is available, but restoration UI is not yet implemented. Do not upload sensitive or patient data. Anyone with access to the site can create their own local vault. No external API or network request is performed by the app; navigation to the repository is explicit. No guarantee against malicious code updates or compromised browsers.

The synthetic model is a mathematical illustration with arbitrary dimensionless parameters. It is not a cancer simulator calibrated against experiments. The app imports summaries from cellgemma_screen.py and viability.py; the JSON is user-provided and not independently verified. GPU inference remains external. Browser end-to-end testing and publication verification are pending.
