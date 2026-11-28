const API_URL = ["localhost", "127.0.0.1", ""].includes(window.location.hostname)
  ? "http://127.0.0.1:8000" : "";

const fields = [
  { name: "gpa_semester_1", label: "Semester 1 GPA", min: 0, max: 4, step: 0.01, value: 2.6, help: "Scale: 0 to 4" },
  { name: "gpa_semester_2", label: "Semester 2 GPA", min: 0, max: 4, step: 0.01, value: 2.0, help: "Scale: 0 to 4" },
  { name: "units_passed", label: "Course units passed", min: 0, max: 24, step: 1, value: 10, help: "Count from the dataset scale" },
  { name: "units_failed", label: "Course units failed", min: 0, max: 17, step: 1, value: 3, help: "Count from the dataset scale" },
  { name: "attendance_rate", label: "Attendance rate", min: 0, max: 100, step: 0.1, value: 72, suffix: "%", help: "Enter a percentage" },
  { name: "assignments_submitted_rate", label: "Assignments submitted", min: 0, max: 100, step: 0.1, value: 68, suffix: "%", help: "Enter a percentage" },
  { name: "missed_deadlines", label: "Missed deadlines", min: 0, max: 20, step: 1, value: 4, help: "Count from the dataset scale" },
  { name: "library_visits_per_month", label: "Library visits per month", min: 0, max: 30, step: 1, value: 2, help: "Count from the dataset scale" },
];

const form = document.getElementById("studentForm");
const fieldsBox = document.getElementById("formFields");

for (const field of fields) {
  const wrapper = document.createElement("div");
  wrapper.className = "field";
  const label = document.createElement("label");
  label.htmlFor = field.name;
  label.textContent = field.label;
  const inputWrap = document.createElement("div");
  inputWrap.className = "input-wrap";
  const input = document.createElement("input");
  input.id = field.name;
  input.name = field.name;
  input.type = "number";
  input.min = field.min;
  input.max = field.max;
  input.step = field.step;
  input.value = field.value;
  input.required = true;
  if (field.suffix) {
    const suffix = document.createElement("span");
    suffix.textContent = field.suffix;
    inputWrap.append(input, suffix);
  } else {
    inputWrap.append(input);
  }
  const help = document.createElement("small");
  help.textContent = field.help;
  wrapper.append(label, inputWrap, help);
  fieldsBox.append(wrapper);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const error = document.getElementById("errorText");
  const result = document.getElementById("result");
  const button = document.getElementById("submitBtn");
  error.textContent = "";
  error.classList.add("hidden");

  const payload = {};
  for (const field of fields) {
    const input = form.elements[field.name];
    if (!input.checkValidity()) {
      input.reportValidity();
      return;
    }
    payload[field.name] = Number(input.value);
  }

  button.disabled = true;
  button.textContent = "Calculating estimate…";
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((item) => `${item.loc?.at(-1) ?? "input"}: ${item.msg}`).join("; ")
        : typeof data.detail === "string" ? data.detail : "The prediction request failed.";
      throw new Error(detail);
    }
    const percent = Number(data.dropout_probability) * 100;
    document.getElementById("probabilityText").textContent = `${percent.toFixed(1)}%`;
    document.getElementById("riskBand").textContent = data.risk_band;
    document.getElementById("riskBand").className = `risk-band ${data.risk_band.startsWith("Higher") ? "high" : data.risk_band.startsWith("Moderate") ? "medium" : "low"}`;
    document.getElementById("meterFill").style.width = `${Math.min(100, Math.max(0, percent))}%`;
    document.getElementById("resultMessage").textContent = data.message;
    document.getElementById("resultNote").textContent = data.note;
    result.classList.remove("hidden");
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    error.textContent = `${err.message} Check that the backend is running at http://127.0.0.1:8000.`;
    error.classList.remove("hidden");
    result.classList.add("hidden");
  } finally {
    button.disabled = false;
    button.textContent = "Estimate dropout risk";
  }
});
