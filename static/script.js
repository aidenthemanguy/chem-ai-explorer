let viewer3d = null;

function init3DViewer() {
  const container = document.getElementById("viewer3d");
  if (!container) {
    console.warn("3D viewer container not found.");
    return;
  }

  // Create a 3Dmol viewer
  viewer3d = $3Dmol.createViewer(container, {
    backgroundColor: "white",
  });
}

function clear3DViewer() {
  const msg = document.getElementById("viewer3dMessage");
  if (viewer3d) {
    viewer3d.clear();
    viewer3d.render();
  }
  if (msg) {
    msg.textContent =
      "The 3D structure will appear here after analysis (if available from PubChem).";
  }
}

function update3DViewer(cid) {
  const msg = document.getElementById("viewer3dMessage");

  if (!viewer3d) {
    console.warn("3D viewer not initialized.");
    if (msg) msg.textContent = "3D viewer not available.";
    return;
  }

  // Clear old model
  viewer3d.clear();
  viewer3d.render();

  if (!cid) {
    if (msg) {
      msg.textContent =
        "No PubChem CID available for this molecule. 3D structure is not available for this entry.";
    }
    return;
  }

  if (msg) {
    msg.textContent = "Loading 3D structure from PubChem via 3Dmol...";
  }

  try {
    // Use 3Dmol's built-in PubChem downloader: "cid:####"
    const srcSpec = "cid:" + cid;
    $3Dmol.download(srcSpec, viewer3d, {}, function () {
      // Apply a simple style and zoom
      viewer3d.setStyle({}, { stick: { radius: 0.15 }, sphere: { scale: 0.3 } });
      viewer3d.zoomTo();
      viewer3d.render();
      if (msg) {
        msg.textContent = "";
      }
    });
  } catch (e) {
    console.error("3D viewer error:", e);
    if (msg) {
      msg.textContent = "Error generating 3D structure.";
    }
  }
}

async function analyzeMolecule() {
  const nameInput = document.getElementById("nameInput");
  const modeSelect = document.getElementById("modeSelect");
  const status = document.getElementById("status");
  const descBox = document.getElementById("description");
  const imgEl = document.getElementById("molImage");
  const imgPlaceholder = document.getElementById("imgPlaceholder");

  if (!nameInput || !status || !descBox) {
    alert("Error: some UI elements are missing.");
    return;
  }

  const name = nameInput.value.trim();
  const mode = modeSelect ? modeSelect.value : "both";

  if (!name) {
    status.textContent = "Please enter a molecule name.";
    return;
  }

  status.textContent = "Analyzing...";
  descBox.textContent = "";
  if (imgEl) {
    imgEl.style.display = "none";
    imgEl.src = "";
  }
  if (imgPlaceholder) {
    imgPlaceholder.style.display = "block";
    imgPlaceholder.textContent = "Generating 2D structure...";
  }

  // Reset 3D viewer state every time
  clear3DViewer();

  try {
    const resp = await fetch("/api/describe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, mode }),
    });

    console.log("Response status:", resp.status);

    if (!resp.ok) {
      let errText = "Error from server.";
      try {
        const err = await resp.json();
        if (err.error) errText = err.error;
      } catch (_) {}
      status.textContent = errText;

      // Don't crash UI; just show messages
      if (imgPlaceholder) {
        imgPlaceholder.style.display = "block";
        imgPlaceholder.textContent = "Error generating 2D structure.";
      }
      const msg = document.getElementById("viewer3dMessage");
      if (msg) {
        msg.textContent = "Error generating 3D structure.";
      }
      return;
    }

    const data = await resp.json();
    console.log("Response data:", data);

    status.textContent = `Found: ${data.name} (SMILES: ${data.smiles}${
      data.cid ? ", CID: " + data.cid : ""
    })`;

    // Text explanation
    descBox.textContent = data.description;

    // 2D structure
    if (data.image && imgEl) {
      imgEl.src = data.image;
      imgEl.style.display = "block";
      if (imgPlaceholder) {
        imgPlaceholder.style.display = "none";
      }
    } else {
      if (imgPlaceholder) {
        imgPlaceholder.style.display = "block";
        imgPlaceholder.textContent = "Could not generate a 2D structure for this molecule.";
      }
    }

    // 3D structure (if CID available)
    update3DViewer(data.cid);
  } catch (e) {
    console.error("Fetch error:", e);
    status.textContent = "An error occurred while analyzing the molecule.";
    if (imgPlaceholder) {
      imgPlaceholder.style.display = "block";
      imgPlaceholder.textContent = "Error generating 2D structure.";
    }
    const msg = document.getElementById("viewer3dMessage");
    if (msg) {
      msg.textContent = "Error generating 3D structure.";
    }
  }
}

// Initialize on page load
window.addEventListener("DOMContentLoaded", () => {
  console.log("script.js loaded");
  // Initialize 3D viewer once
  init3DViewer();
  clear3DViewer();

  const input = document.getElementById("nameInput");
  if (input) {
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        analyzeMolecule();
      }
    });
  }
});







