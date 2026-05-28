const fileInput = document.getElementById('fileInput');
const fileName = document.getElementById('fileName');
const imagePreview = document.getElementById('imagePreview');
const fileLabel = document.querySelector('.file-label');

fileInput.addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        displayImage(file);
    }
});

['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    fileLabel.addEventListener(eventName, preventDefaults, false);
    document.body.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

['dragenter', 'dragover'].forEach(eventName => {
    fileLabel.addEventListener(eventName, () => fileLabel.classList.add('drag-over'), false);
});

['dragleave', 'drop'].forEach(eventName => {
    fileLabel.addEventListener(eventName, () => fileLabel.classList.remove('drag-over'), false);
});

fileLabel.addEventListener('drop', function(e) {
    const files = e.dataTransfer.files;

    if (files.length > 0) {
        const file = files[0];

        if (file.type.startsWith('image/')) {
            fileInput.files = files;
            displayImage(file);
        } else {
            alert('Prosze przeslac plik obrazu (JPG, PNG)');
        }
    }
}, false);

function displayImage(file) {
    fileName.textContent = file.name;
    fileName.style.color = '#2563eb';
    fileName.style.fontWeight = '500';

    const reader = new FileReader();
    reader.onload = function(e) {
        imagePreview.innerHTML = `
            <img src="${e.target.result}" alt="Preview">
            <p class="preview-info">Plik gotowy do analizy</p>
        `;
    };
    reader.readAsDataURL(file);
}
