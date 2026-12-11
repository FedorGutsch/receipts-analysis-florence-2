(function () {
  const body = document.getElementById("items-body");
  const addButton = document.getElementById("add-row");
  const template = document.getElementById("item-row-template");
  const sumNode = document.getElementById("item-sum");

  function moneyValue(input) {
    const value = Number.parseFloat(input.value);
    return Number.isFinite(value) ? value : 0;
  }

  function recalc() {
    if (!body || !sumNode) return;
    let sum = 0;
    body.querySelectorAll('input[name="item_amount"]').forEach((input) => {
      sum += moneyValue(input);
    });
    sumNode.textContent = sum.toLocaleString("id-ID", { maximumFractionDigits: 3 });
  }

  function bindRemove(row) {
    const button = row.querySelector(".remove-row");
    if (button) {
      button.addEventListener("click", () => {
        row.remove();
        recalc();
      });
    }
  }

  if (body) {
    body.querySelectorAll("tr").forEach(bindRemove);
    body.addEventListener("input", recalc);
    recalc();
  }

  if (addButton && template && body) {
    addButton.addEventListener("click", () => {
      const fragment = template.content.cloneNode(true);
      const row = fragment.querySelector("tr");
      body.appendChild(fragment);
      bindRemove(row);
      const first = row.querySelector('input[name="item_name"]');
      if (first) first.focus();
      recalc();
    });
  }
})();
