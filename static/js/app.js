(() => {
  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/png", "image/jpeg", "image/jpg"]);
  const VALID_SECTIONS = new Set(["dashboard", "inspect", "performance", "analytics", "about"]);

  const sidebar = document.getElementById("sidebar");
  const sidebarToggle = document.getElementById("sidebarToggle");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const navItems = document.querySelectorAll(".nav-item[data-section]");
  const gotoButtons = document.querySelectorAll("[data-goto]");
  const sections = document.querySelectorAll(".page-section");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("imageInput");
  const browseBtn = document.getElementById("browseBtn");
  const previewBox = document.getElementById("previewBox");
  const previewImg = document.getElementById("previewImg");
  const previewName = document.getElementById("previewName");
  const previewMeta = document.getElementById("previewMeta");
  const inspectBtn = document.getElementById("inspectBtn");
  const clearBtn = document.getElementById("clearBtn");
  const errorBox = document.getElementById("uploadError");
  const loadingBar = document.getElementById("loadingBar");

  const emptyResult = document.getElementById("resultEmpty");
  const resultContent = document.getElementById("resultContent");
  const verdictBanner = document.getElementById("verdictBanner");
  const verdictTitle = document.getElementById("verdictTitle");
  const verdictSub = document.getElementById("verdictSub");
  const resOrigImg = document.getElementById("resOrigImg");
  const resReconImg = document.getElementById("resReconImg");
  const resHeatmapImg = document.getElementById("resHeatmapImg");
  const resScore = document.getElementById("resScore");
  const resThreshold = document.getElementById("resThreshold");
  const resConfidence = document.getElementById("resConfidence");
  const gaugeMarker = document.getElementById("gaugeMarker");
  const gaugeThresh = document.getElementById("gaugeThresh");
  const gaugeScoreText = document.getElementById("gaugeScoreText");
  const gaugeThreshText = document.getElementById("gaugeThreshText");
  const inspectAnotherBtn = document.getElementById("inspectAnotherBtn");

  const statTotal = document.getElementById("statTotal");
  const statNormal = document.getElementById("statNormal");
  const statDefected = document.getElementById("statDefected");

  let selectedFile = null;
  let previewObjectUrl = null;

  function closeMobileSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (sidebarBackdrop) sidebarBackdrop.classList.add("hidden");
    if (sidebarToggle) sidebarToggle.setAttribute("aria-expanded", "false");
  }

  function openMobileSidebar() {
    if (sidebar) sidebar.classList.add("open");
    if (sidebarBackdrop) sidebarBackdrop.classList.remove("hidden");
    if (sidebarToggle) sidebarToggle.setAttribute("aria-expanded", "true");
  }

  function activateSection(sectionKey, updateHash = true) {
    const key = VALID_SECTIONS.has(sectionKey) ? sectionKey : "dashboard";
    navItems.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.section === key);
    });
    sections.forEach((sec) => {
      sec.classList.toggle("active", sec.id === `section-${key}`);
    });
    if (updateHash) {
      history.replaceState(null, "", `#${key}`);
    }
    closeMobileSidebar();
  }

  navItems.forEach((btn) => {
    btn.addEventListener("click", () => activateSection(btn.dataset.section));
  });

  gotoButtons.forEach((btn) => {
    btn.addEventListener("click", () => activateSection(btn.dataset.goto));
  });

  if (sidebarToggle) {
    sidebarToggle.addEventListener("click", () => {
      if (sidebar.classList.contains("open")) {
        closeMobileSidebar();
      } else {
        openMobileSidebar();
      }
    });
  }

  if (sidebarBackdrop) {
    sidebarBackdrop.addEventListener("click", closeMobileSidebar);
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function validateFile(file) {
    if (!file) return "Please select an image file.";
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    const validExt = ["png", "jpg", "jpeg"].includes(ext);
    const validMime = !file.type || ALLOWED_TYPES.has(file.type.toLowerCase());
    if (!validExt || !validMime) {
      return "Unsupported file format. Please upload a PNG, JPG, or JPEG image.";
    }
    if (file.size <= 0) {
      return "The selected file is empty.";
    }
    if (file.size > MAX_BYTES) {
      return "File is too large. Maximum allowed size is 10 MB.";
    }
    return null;
  }

  function handleFileSelection(file) {
    clearError();
    const err = validateFile(file);
    if (err) {
      selectedFile = null;
      previewBox.classList.add("hidden");
      inspectBtn.disabled = true;
      showError(err);
      return;
    }

    selectedFile = file;
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = URL.createObjectURL(file);
    previewImg.src = previewObjectUrl;
    previewName.textContent = file.name;
    previewMeta.textContent = `${formatBytes(file.size)} · Ready for inspection`;
    previewBox.classList.remove("hidden");
    inspectBtn.disabled = false;
  }

  function resetSelection() {
    selectedFile = null;
    fileInput.value = "";
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    previewBox.classList.add("hidden");
    inspectBtn.disabled = true;
    clearError();
  }

  function renderResult(data) {
    emptyResult.classList.add("hidden");
    resultContent.classList.remove("hidden");

    verdictBanner.classList.remove("normal", "defected");
    if (data.is_defected) {
      verdictBanner.classList.add("defected");
      verdictTitle.textContent = "DEFECTED";
      verdictSub.textContent = "Anomaly score exceeded the calibrated threshold.";
    } else {
      verdictBanner.classList.add("normal");
      verdictTitle.textContent = "NORMAL";
      verdictSub.textContent = "Product image matches expected defect-free distribution.";
    }

    const bust = `?t=${Date.now()}`;
    resOrigImg.src = `${data.image_url}${bust}`;
    resReconImg.src = `${data.recon_url}${bust}`;
    resHeatmapImg.src = `${data.heatmap_url}${bust}`;

    resScore.textContent = Number(data.score).toFixed(6);
    resThreshold.textContent = Number(data.threshold).toFixed(6);
    resConfidence.textContent = `${Number(data.confidence).toFixed(1)}%`;

    const maxScale = Math.max(data.threshold * 1.6, data.score * 1.15, 0.01);
    const threshPct = Math.min(Math.max((data.threshold / maxScale) * 100, 5), 95);
    const scorePct = Math.min(Math.max((data.score / maxScale) * 100, 2), 98);
    gaugeThresh.style.left = `${threshPct}%`;
    gaugeMarker.style.left = `${scorePct}%`;
    gaugeScoreText.textContent = `Score: ${Number(data.score).toFixed(4)}`;
    gaugeThreshText.textContent = `Threshold: ${Number(data.threshold).toFixed(4)}`;

    if (data.stats) {
      statTotal.textContent = data.stats.total_inspected;
      statNormal.textContent = data.stats.normal_count;
      statDefected.textContent = data.stats.defected_count;
    }
  }

  async function runInspection() {
    if (!selectedFile) return;
    clearError();
    loadingBar.classList.remove("hidden");
    inspectBtn.disabled = true;

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch("/api/inspect", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        showError(data.error || "Inspection failed. Please try a different image.");
      } else {
        renderResult(data);
      }
    } catch (_err) {
      showError("Network or server error occurred while inspecting the image.");
    } finally {
      loadingBar.classList.add("hidden");
      inspectBtn.disabled = !selectedFile;
    }
  }

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      handleFileSelection(fileInput.files[0]);
    }
  });

  inspectBtn.addEventListener("click", runInspection);
  clearBtn.addEventListener("click", resetSelection);

  inspectAnotherBtn.addEventListener("click", () => {
    resetSelection();
    resultContent.classList.add("hidden");
    emptyResult.classList.remove("hidden");
  });

  if (window.__INITIAL_RESULT__) {
    activateSection("inspect", false);
    renderResult(window.__INITIAL_RESULT__);
  } else {
    const initialHash = window.location.hash.replace("#", "");
    if (VALID_SECTIONS.has(initialHash)) {
      activateSection(initialHash, false);
    }
  }
})();
