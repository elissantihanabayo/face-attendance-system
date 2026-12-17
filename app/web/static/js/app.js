// FaceAttend UI helpers
document.addEventListener('DOMContentLoaded', () => {
  // Auto-hide flash messages after a few seconds
  const flashes = document.querySelectorAll('.flash');
  if (flashes.length > 0) {
    setTimeout(() => {
      flashes.forEach(el => {
        el.style.transition = 'opacity 0.4s ease';
        el.style.opacity = '0';
        setTimeout(() => el.remove(), 400);
      });
    }, 4000);
  }
});
