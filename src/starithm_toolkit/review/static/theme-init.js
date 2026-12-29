// Runs before the page paints, so the saved theme shows without a flash.
try { if (localStorage.getItem("review-theme") === "light") document.documentElement.classList.add("light"); } catch (e) {}
