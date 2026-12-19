const form = document.querySelector(".analysis-form");
const threshold = document.querySelector("#threshold");
const thresholdValue = document.querySelector("#threshold-value");

if (threshold && thresholdValue) {
  threshold.addEventListener("input", () => {
    thresholdValue.value = Number(threshold.value).toFixed(2);
  });
}

if (form) {
  form.addEventListener("submit", () => {
    const button = form.querySelector('button[type="submit"]');
    if (button) {
      button.disabled = true;
      button.querySelector(".button-label").textContent = "Processing resumes...";
    }
  });
}
