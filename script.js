document.addEventListener("DOMContentLoaded", function () {

    const form = document.getElementById("audioForm");
    const fileInput = document.getElementById("audioFile");
    const errorMsg = document.getElementById("error-msg");
    const player = document.getElementById("player");

    let mediaRecorder;
    let audioChunks = [];

    /* ---------- FORM VALIDATION ---------- */
    form.addEventListener("submit", function (e) {
        if (!fileInput.files.length) {
            e.preventDefault();
            errorMsg.textContent = "⚠️ Please upload or record an audio file.";
        } else {
            errorMsg.textContent = "";
        }
    });

    /* ---------- START RECORD ---------- */
    window.startRecording = function () {
        navigator.mediaDevices.getUserMedia({ audio: true })
            .then(stream => {
                mediaRecorder = new MediaRecorder(stream);
                audioChunks = [];
                mediaRecorder.start();

                mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
            })
            .catch(() => {
                errorMsg.textContent = "⚠️ Microphone permission denied.";
            });
    };

    /* ---------- STOP RECORD ---------- */
    window.stopRecording = function () {
        if (!mediaRecorder) return;

        mediaRecorder.stop();

        mediaRecorder.onstop = () => {
            const blob = new Blob(audioChunks, { type: "audio/wav" });
            const audioURL = URL.createObjectURL(blob);

            // preview
            player.src = audioURL;

            // attach to file input for Flask
            const file = new File([blob], "recorded.wav", { type: "audio/wav" });
            const dataTransfer = new DataTransfer();
            dataTransfer.items.add(file);
            fileInput.files = dataTransfer.files;
        };
    };
});
