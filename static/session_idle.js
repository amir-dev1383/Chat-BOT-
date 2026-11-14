(function () {
  const script = document.currentScript;
  if (!script || window.__medrikSessionIdleStarted) return;
  window.__medrikSessionIdleStarted = true;

  const timeoutMs = Number(script.dataset.timeoutSeconds) * 1000 || 45 * 60 * 1000;
  const storageKey = `medrik_last_activity_${script.dataset.userId}`;
  const loginUrl = "/login?expired=1";
  let lastActivity = Date.now();
  let lastPing = lastActivity;
  let timerId;
  let pingInFlight = false;
  let redirecting = false;

  function sharedLastActivity() {
    try {
      const saved = Number(localStorage.getItem(storageKey));
      if (Number.isFinite(saved) && saved > lastActivity) lastActivity = saved;
    } catch (error) {
      // The server still enforces the limit if browser storage is unavailable.
    }
    return lastActivity;
  }

  function expireIfIdle() {
    if (redirecting) return true;
    if (Date.now() - sharedLastActivity() < timeoutMs) return false;
    redirecting = true;
    window.location.replace(loginUrl);
    return true;
  }

  function scheduleCheck() {
    window.clearTimeout(timerId);
    if (redirecting) return;
    const remaining = timeoutMs - (Date.now() - sharedLastActivity());
    timerId = window.setTimeout(function () {
      if (!expireIfIdle()) scheduleCheck();
    }, Math.max(1000, Math.min(remaining, 60 * 1000)));
  }

  function pingServer() {
    if (pingInFlight) return;
    pingInFlight = true;
    fetch("/session/activity", {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Accept": "application/json",
        "X-CSRF-Token": script.dataset.csrfToken
      }
    }).then(function (response) {
      if (response.status === 401) {
        redirecting = true;
        window.location.replace(loginUrl);
      }
    }).catch(function () {
      // The next authenticated request will verify the server-side clock.
    }).finally(function () {
      pingInFlight = false;
    });
  }

  function recordActivity() {
    if (expireIfIdle()) return;
    const now = Date.now();
    if (now - lastActivity < 5000) return;
    lastActivity = now;
    try {
      localStorage.setItem(storageKey, String(now));
    } catch (error) {}
    scheduleCheck();
    if (now - lastPing >= 60 * 1000) {
      lastPing = now;
      pingServer();
    }
  }

  try {
    localStorage.setItem(storageKey, String(lastActivity));
  } catch (error) {}
  scheduleCheck();

  ["pointermove", "pointerdown", "keydown", "touchstart", "scroll"].forEach(function (name) {
    document.addEventListener(name, recordActivity, { passive: true });
  });
  window.addEventListener("focus", recordActivity);
  document.addEventListener("visibilitychange", function () {
    if (!document.hidden) recordActivity();
  });
  window.addEventListener("storage", function (event) {
    if (event.key === storageKey) scheduleCheck();
  });
})();
