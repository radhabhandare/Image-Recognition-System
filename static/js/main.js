document.addEventListener('DOMContentLoaded', function() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const previewSection = document.getElementById('previewSection');
    const previewImage = document.getElementById('previewImage');
    const predictionsDiv = document.getElementById('predictions');
    const confidenceBarsDiv = document.getElementById('confidenceBars');
    const featuresDiv = document.getElementById('features');
    const loadingDiv = document.getElementById('loading');
    const errorDiv = document.getElementById('error');

    // Click upload area
    uploadArea.addEventListener('click', () => {
        fileInput.click();
    });

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#764ba2';
        uploadArea.style.background = '#f0f2ff';
    });

    uploadArea.addEventListener('dragleave', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#667eea';
        uploadArea.style.background = '#f8f9ff';
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#667eea';
        uploadArea.style.background = '#f8f9ff';
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        // Check file type
        const allowedTypes = ['image/jpeg', 'image/png', 'image/jpg', 'image/gif', 'image/bmp'];
        if (!allowedTypes.includes(file.type)) {
            showError('Please upload a valid image file (JPG, PNG, JPEG, GIF, BMP)');
            return;
        }

        // Check file size (16MB max)
        if (file.size > 16 * 1024 * 1024) {
            showError('File size must be less than 16MB');
            return;
        }

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewSection.classList.remove('hidden');
        };
        reader.readAsDataURL(file);

        // Upload and predict
        uploadAndPredict(file);
    }

    async function uploadAndPredict(file) {
        // Show loading
        loadingDiv.classList.remove('hidden');
        errorDiv.classList.add('hidden');
        predictionsDiv.innerHTML = '';
        confidenceBarsDiv.innerHTML = '';
        featuresDiv.innerHTML = '';

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.success) {
                displayResults(data);
            } else {
                showError(data.error || 'An error occurred during prediction');
            }
        } catch (error) {
            showError('Failed to connect to the server. Please try again.');
            console.error('Error:', error);
        } finally {
            loadingDiv.classList.add('hidden');
        }
    }

    function displayResults(data) {
        // Display predictions
        let predictionsHtml = '';
        data.predictions.forEach(pred => {
            predictionsHtml += `
                <div class="prediction-item">
                    <span class="prediction-class">${pred.class}</span>
                    <span class="prediction-confidence">${(pred.confidence * 100).toFixed(2)}%</span>
                </div>
            `;
        });
        predictionsDiv.innerHTML = predictionsHtml;

        // Display confidence bars
        let barsHtml = '';
        data.predictions.forEach(pred => {
            const percentage = (pred.confidence * 100).toFixed(2);
            barsHtml += `
                <div class="confidence-bar-item">
                    <div class="confidence-bar-label">
                        <span>${pred.class}</span>
                        <span>${percentage}%</span>
                    </div>
                    <div class="bar-container">
                        <div class="bar-fill" style="width: ${percentage}%"></div>
                    </div>
                </div>
            `;
        });
        confidenceBarsDiv.innerHTML = barsHtml;

        // Display features
        const features = data.features;
        let featuresHtml = '<h4>Image Features</h4>';
        featuresHtml += `
            <div class="feature-item">
                <span class="feature-label">Dimensions:</span>
                <span class="feature-value">${features.dimensions}</span>
            </div>
            <div class="feature-item">
                <span class="feature-label">Brightness:</span>
                <span class="feature-value">${features.brightness}</span>
            </div>
            <div class="feature-item">
                <span class="feature-label">Edge Density:</span>
                <span class="feature-value">${features.edge_density}</span>
            </div>
        `;
        featuresDiv.innerHTML = featuresHtml;

        // Animate bars
        setTimeout(() => {
            document.querySelectorAll('.bar-fill').forEach(bar => {
                bar.style.width = bar.style.width;
            });
        }, 100);
    }

    function showError(message) {
        errorDiv.textContent = message;
        errorDiv.classList.remove('hidden');
        loadingDiv.classList.add('hidden');
    }
});