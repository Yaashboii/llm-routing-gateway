// Copies the static files next to the compiled script.
import { copyFileSync } from "node:fs";

for (const name of ["index.html", "style.css"]) copyFileSync(`src/${name}`, `dist/${name}`);
copyFileSync("../evals/results.json", "dist/results.json");
