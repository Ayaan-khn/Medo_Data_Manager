# Medo UI prototype

This is a standalone HTML/CSS/JavaScript UI in the `app_ui` folder. It is separate from the current Python face detector, recognizer, matcher, and person registry.

## Files
- `index.html` — page structure and all UI views
- `styles.css` — responsive dark cinematic theme with Burnished Amber accents
- `app.js` — navigation, demo search/filter, and prototype dialogs

## Run
Open `index.html` in a browser, or use PyCharm's HTML preview. This is a visual prototype only:
- The photos, people, and counts shown are illustrative demo content.
- It does not read `C:\medo_data`, access your registry, or launch the Python scanner.
- Demo images and fonts load from external sites when online. For fully offline operation, replace remote image URLs with local assets and use local/system fonts.

## Planned integration
The eventual Windows application can use a lightweight Python desktop bridge (for example, pywebview) to connect UI actions to the existing local Python engine. Keep integration code separate from presentation code. This folder does not modify any existing Python files.
