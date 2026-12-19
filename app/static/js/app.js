const jsonHeaders = { "Content-Type": "application/json" };

function serializeForm(form) {
  const data = Object.fromEntries(new FormData(form).entries());
  for (const checkbox of form.querySelectorAll("input[type='checkbox']")) {
    data[checkbox.name] = checkbox.checked;
  }
  return data;
}

const patientForm = document.querySelector("#patientForm");
if (patientForm) {
  patientForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = document.querySelector("#patientMessage");
    message.textContent = "Saving patient...";
    const payload = serializeForm(patientForm);
    payload.age = Number(payload.age);
    payload.weight = payload.weight ? Number(payload.weight) : null;
    payload.height = payload.height ? Number(payload.height) : null;
    try {
      const response = await fetch("/api/patients", { method: "POST", headers: jsonHeaders, body: JSON.stringify(payload) });
      if (response.status === 401) {
        window.location.href = "/login";
        return;
      }
      const result = await response.json();
      if (!response.ok) {
        message.textContent = formatApiError(result.detail) || "Unable to register patient.";
        return;
      }
      showRegisteredPatient(result.patient, result.diagnosed, result.duplicate);
      upsertPatientRecord(result.patient, result.diagnosed);
      message.textContent = result.duplicate
        ? `This phone already exists. Patient ID is ${result.patient.id}.`
        : `Patient registered successfully. Patient ID is ${result.patient.id}.`;
      if (!result.duplicate) {
        patientForm.reset();
      }
    } catch {
      message.textContent = "Server error while registering patient. Please try again.";
    }
  });
}

function patientStatusLabel(diagnosed) {
  return diagnosed ? "Yes Diagnosed" : "Still Not Diagnosed";
}

function patientStatusClass(diagnosed) {
  return diagnosed ? "diagnosed" : "pending";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function showRegisteredPatient(patient, diagnosed, duplicate) {
  const card = document.querySelector("#registeredPatientCard");
  if (!card) return;
  card.classList.remove("is-hidden");
  document.querySelector("#registeredPatientId").textContent = patient.id;
  document.querySelector("#registeredPatientStatus").textContent = patientStatusLabel(diagnosed);
  document.querySelector("#registeredPatientStatus").className = `status-pill ${patientStatusClass(diagnosed)}`;
  document.querySelector("#registeredPatientDetails").textContent =
    `${duplicate ? "Existing patient found" : "New patient saved"}: ${patient.name}, ${patient.age} years, ${patient.gender}, ${patient.phone}`;
  document.querySelector("#registeredPatientDiagnoseLink").href = `/opd?patient_id=${patient.id}`;
}

function upsertPatientRecord(patient, diagnosed) {
  const tableBody = document.querySelector("#patientRecordsTable tbody");
  if (!tableBody) return;
  const existingRow = tableBody.querySelector(`[data-patient-id="${patient.id}"]`);
  const row = existingRow || document.createElement("tr");
  row.dataset.patientId = patient.id;
  row.innerHTML = `
    <td class="strong-id">#${patient.id}</td>
    <td>${escapeHtml(patient.name)}</td>
    <td>${escapeHtml(patient.age)} / ${escapeHtml(patient.gender)}</td>
    <td>${escapeHtml(patient.phone)}</td>
    <td>${escapeHtml(patient.blood_group || "-")}</td>
    <td>${escapeHtml(patient.existing_diseases || "-")}</td>
    <td><span class="status-pill ${patientStatusClass(diagnosed)}">${patientStatusLabel(diagnosed)}</span></td>
    <td><a class="table-action" href="/api/patients/${patient.id}/download" download>Download</a></td>
  `;
  const emptyCell = tableBody.querySelector(".empty-cell");
  if (emptyCell) {
    tableBody.innerHTML = "";
  }
  if (!existingRow) {
    tableBody.prepend(row);
  }
}

const symptomForm = document.querySelector("#symptomForm");
if (symptomForm) {
  symptomForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = document.querySelector("#diagnosisMessage");
    const submitButton = symptomForm.querySelector("button[type='submit']");
    const formData = serializeForm(symptomForm);
    const visibleId = symptomForm.querySelector("[name='patient_id_visible']").value;
    const patientId = Number(visibleId || formData.patient_id);
    const payload = {
      patient_id: patientId,
      symptoms_text: (formData.symptoms_text || "").trim(),
      duration: (formData.duration || "").trim(),
      fever: Boolean(formData.fever),
      cough: Boolean(formData.cough),
      pain: (formData.pain || "").trim(),
      allergies: (formData.allergies || "").trim(),
      previous_history: (formData.previous_history || "").trim(),
    };
    if (!Number.isInteger(payload.patient_id) || payload.patient_id < 1) {
      message.textContent = "Please register the patient first, then enter a valid patient ID.";
      return;
    }
    if (payload.symptoms_text.length < 2) {
      message.textContent = "Please enter symptoms before generating diagnosis.";
      return;
    }
    message.textContent = "Analyzing symptoms and generating prescription...";
    if (submitButton) submitButton.disabled = true;
    try {
      const response = await fetch("/api/diagnosis", { method: "POST", headers: jsonHeaders, body: JSON.stringify(payload) });
      if (response.status === 401) {
        window.location.href = "/login";
        return;
      }
      const result = await response.json();
      if (!response.ok) {
        message.textContent = result.detail === "Patient not found"
          ? "Patient not found. Please register the patient first or check the patient ID."
          : formatApiError(result.detail) || "Diagnosis failed.";
        return;
      }
      window.location.href = `/result/${result.prescription.id}`;
    } catch {
      message.textContent = "Server error while generating diagnosis. Please check the terminal traceback.";
    } finally {
      if (submitButton) submitButton.disabled = false;
    }
  });
}

function formatApiError(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => item.msg || JSON.stringify(item)).join(" ");
  }
  if (detail && typeof detail === "object") return detail.message || JSON.stringify(detail);
  return "";
}

function speakText(text) {
  return new Promise((resolve) => {
    if (!window.speechSynthesis) {
      resolve();
      return;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.onend = resolve;
    utterance.onerror = resolve;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  });
}

function listenOnce() {
  return new Promise((resolve, reject) => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      reject(new Error("Speech recognition is not available in this browser."));
      return;
    }
    const recognition = new SpeechRecognition();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    recognition.onresult = (event) => resolve(event.results[0][0].transcript.trim());
    recognition.onerror = () => reject(new Error("I could not hear clearly. Please try again."));
    recognition.onend = () => resolve("");
    recognition.start();
  });
}

function answerLooksPositive(answer) {
  return /\b(yes|yeah|yep|true|have|fever|cough)\b/i.test(answer);
}

const guidedInterviewBtn = document.querySelector("#guidedInterviewBtn");
if (guidedInterviewBtn) {
  guidedInterviewBtn.addEventListener("click", async () => {
    const message = document.querySelector("#diagnosisMessage");
    const steps = [
      { question: "What symptoms do you have?", selector: "[name='symptoms_text']" },
      { question: "Since when do you have these symptoms?", selector: "[name='duration']" },
      { question: "Do you have any pain? If yes, where is the pain?", selector: "[name='pain']" },
      { question: "Do you have any allergies?", selector: "[name='allergies']" },
      { question: "Tell me your previous medical history.", selector: "[name='previous_history']" },
      { question: "Do you have fever? Say yes or no.", selector: "[name='fever']", type: "checkbox" },
      { question: "Do you have cough? Say yes or no.", selector: "[name='cough']", type: "checkbox" },
    ];
    guidedInterviewBtn.disabled = true;
    guidedInterviewBtn.textContent = "Listening...";
    try {
      for (const step of steps) {
        message.textContent = step.question;
        await speakText(step.question);
        const answer = await listenOnce();
        const field = symptomForm.querySelector(step.selector);
        if (!field || !answer) continue;
        if (step.type === "checkbox") {
          field.checked = answerLooksPositive(answer);
        } else {
          field.value = answer;
        }
      }
      message.textContent = "Interview completed. Review the answers, then generate diagnosis.";
    } catch (error) {
      message.textContent = error.message;
    } finally {
      guidedInterviewBtn.disabled = false;
      guidedInterviewBtn.textContent = "Ask Questions";
    }
  });
}

const readBtn = document.querySelector("#readBtn");
if (readBtn) {
  readBtn.addEventListener("click", () => {
    const text = "What symptoms do you have? Since when? Any fever, cough, pain, allergies, or previous medical history?";
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  });
}

const cameraBtn = document.querySelector("#cameraBtn");
if (cameraBtn) {
  cameraBtn.addEventListener("click", async () => {
    const video = document.querySelector("#cameraPreview");
    try {
      video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    } catch {
      cameraBtn.textContent = "Camera Permission Needed";
    }
  });
}

const markReviewedBtn = document.querySelector("#markReviewedBtn");
if (markReviewedBtn) {
  markReviewedBtn.addEventListener("click", async () => {
    const prescriptionId = markReviewedBtn.dataset.prescriptionId;
    const message = document.querySelector("#reviewMessage");
    const pill = document.querySelector("#prescriptionReviewStatus");
    markReviewedBtn.disabled = true;
    try {
      const response = await fetch(`/api/prescriptions/${prescriptionId}/review`, {
        method: "POST",
        headers: jsonHeaders,
        body: JSON.stringify({ status: "reviewed" }),
      });
      if (response.status === 401) {
        window.location.href = "/login";
        return;
      }
      const result = await response.json();
      if (!response.ok) {
        message.textContent = formatApiError(result.detail) || "Unable to update review status.";
        markReviewedBtn.disabled = false;
        return;
      }
      if (pill) {
        pill.textContent = "Clinician Reviewed";
        pill.className = "status-pill diagnosed";
      }
      message.textContent = `Reviewed by ${result.reviewed_by}.`;
      markReviewedBtn.remove();
    } catch {
      message.textContent = "Server error while saving clinician review.";
      markReviewedBtn.disabled = false;
    }
  });
}

const staffCreateForm = document.querySelector("#staffCreateForm");
if (staffCreateForm) {
  staffCreateForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = document.querySelector("#staffCreateMessage");
    const payload = serializeForm(staffCreateForm);
    try {
      const response = await fetch("/api/admin/users", {
        method: "POST",
        headers: jsonHeaders,
        body: JSON.stringify(payload),
      });
      const result = await response.json();
      if (!response.ok) {
        message.textContent = formatApiError(result.detail) || "Unable to create staff account.";
        return;
      }
      message.textContent = `Created ${result.role} account '${result.username}'. Refresh to view.`;
      staffCreateForm.reset();
    } catch {
      message.textContent = "Server error while creating staff account.";
    }
  });
}

async function handleAdminAction(button, url, bodyObj) {
  const message = document.querySelector("#adminActionMessage");
  button.disabled = true;
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: jsonHeaders,
      body: bodyObj ? JSON.stringify(bodyObj) : undefined,
    });
    const result = await response.json();
    if (!response.ok) {
      if (message) message.textContent = formatApiError(result.detail) || "Action failed.";
      button.disabled = false;
      return;
    }
    window.location.reload();
  } catch {
    if (message) message.textContent = "Server error while running action.";
    button.disabled = false;
  }
}

for (const btn of document.querySelectorAll(".approve-source-btn")) {
  btn.addEventListener("click", () => {
    handleAdminAction(btn, `/api/data/sources/${btn.dataset.sourceId}/approve`, {
      verification_status: "verified",
      approval_status: "approved",
    });
  });
}

for (const btn of document.querySelectorAll(".approve-model-btn")) {
  btn.addEventListener("click", () => {
    handleAdminAction(btn, `/api/mlops/models/${btn.dataset.modelId}/approve`);
  });
}

for (const btn of document.querySelectorAll(".activate-model-btn")) {
  btn.addEventListener("click", () => {
    handleAdminAction(btn, `/api/mlops/models/${btn.dataset.modelId}/activate`);
  });
}

for (const btn of document.querySelectorAll(".run-baseline-btn")) {
  btn.addEventListener("click", () => {
    handleAdminAction(btn, `/api/mlops/experiments/${btn.dataset.experimentId}/run-baseline`);
  });
}

for (const btn of document.querySelectorAll(".export-bundle-btn")) {
  btn.addEventListener("click", () => {
    handleAdminAction(btn, `/api/mlops/experiments/${btn.dataset.experimentId}/export-bundle`);
  });
}

for (const btn of document.querySelectorAll(".review-eval-btn")) {
  btn.addEventListener("click", () => {
    handleAdminAction(btn, `/api/mlops/evaluations/${btn.dataset.reportId}/review`, {
      clinician_reviewed: true,
      review_notes: "Reviewed via Admin Dashboard",
    });
  });
}

for (const btn of document.querySelectorAll(".rollback-model-btn")) {
  btn.addEventListener("click", () => {
    handleAdminAction(btn, `/api/mlops/models/${btn.dataset.modelId}/rollback`);
  });
}
