let installPrompt;
const installButton = document.querySelector("#pwa-install");
const installHelp = document.querySelector("#install-help");

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/service-worker.js").catch(error => {
      console.error("Service worker registration failed:", error);
    });
  });
}

window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  installPrompt = event;
});

installButton?.addEventListener("click", async () => {
  if (installPrompt) {
    installPrompt.prompt();
    await installPrompt.userChoice;
    installPrompt = null;
    return;
  }

  const isAppleMobile = /iPhone|iPad|iPod/i.test(navigator.userAgent);
  const alreadyInstalled = window.matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
  installHelp.hidden = false;
  if (alreadyInstalled) {
    installHelp.textContent = "Fieldwise is already installed.";
  } else if (isAppleMobile) {
    installHelp.textContent = "In Safari, tap Share, then Add to Home Screen.";
  } else {
    installHelp.textContent = "In Chrome, open the menu (⋮) and choose Install app or Add to Home screen.";
  }
});
