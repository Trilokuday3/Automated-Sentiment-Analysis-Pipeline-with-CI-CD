// options.js

document.addEventListener("DOMContentLoaded", () => {
  const apiKeyInput = document.getElementById("apiKey");
  const apiUrlInput = document.getElementById("apiUrl");
  const backendApiKeyInput = document.getElementById("backendApiKey");
  const saveButton = document.getElementById("save");
  const statusDiv = document.getElementById("status");

  chrome.storage.sync.get(["apiKey", "apiUrl", "backendApiKey"], (stored) => {
    if (stored.apiKey) apiKeyInput.value = stored.apiKey;
    if (stored.apiUrl) apiUrlInput.value = stored.apiUrl;
    if (stored.backendApiKey) backendApiKeyInput.value = stored.backendApiKey;
  });

  saveButton.addEventListener("click", async () => {
    const apiKey = apiKeyInput.value.trim();
    const apiUrl = apiUrlInput.value.trim().replace(/\/+$/, "");
    const backendApiKey = backendApiKeyInput.value.trim();

    if (apiUrl) {
      // Manifest V3 only ships broad "*://*/*" access as an optional permission, so the
      // extension has to request it at runtime for whatever backend origin the user enters.
      let origin;
      try {
        origin = `${new URL(apiUrl).origin}/*`;
      } catch (e) {
        statusDiv.style.color = "#ff5252";
        statusDiv.textContent = "That doesn't look like a valid URL.";
        return;
      }

      const granted = await chrome.permissions.request({ origins: [origin] });
      if (!granted) {
        statusDiv.style.color = "#ff5252";
        statusDiv.textContent = "Permission for that URL was denied, so it wasn't saved.";
        return;
      }
    }

    chrome.storage.sync.set({ apiKey, apiUrl, backendApiKey }, () => {
      statusDiv.style.color = "#4caf50";
      statusDiv.textContent = "Saved.";
      setTimeout(() => {
        statusDiv.textContent = "";
      }, 2000);
    });
  });
});
