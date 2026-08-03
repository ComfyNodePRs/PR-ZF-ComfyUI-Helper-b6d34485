import { app } from "../../../scripts/app.js";

const EXTENSION_NAME = "ZF.Helper.EasySizePresets";
const NODE_NAMES = new Set([
	"ZFEasySizeImage",
	"ZFEasySizeSettings",
]);
const LEGACY_PREFIX = /^(?:SD1\.5|SDXL|FLUX|WAN|QWEN)\s+/;

function migratePreset(node) {
	const widget = node.widgets?.find((item) => item.name === "preset");
	if (!widget || typeof widget.value !== "string") return;

	const suffix = widget.value.replace(LEGACY_PREFIX, "");
	if (suffix === widget.value) return;

	const values = widget.options?.values;
	const migrated = Array.isArray(values)
		? values.find((value) => String(value).endsWith(suffix))
		: null;
	if (!migrated) return;

	widget.value = migrated;
	widget.callback?.(migrated);
	node.graph?.setDirtyCanvas?.(true, true);
}

app.registerExtension({
	name: EXTENSION_NAME,
	async beforeRegisterNodeDef(nodeType, nodeData) {
		if (!NODE_NAMES.has(nodeData.name)) return;

		const originalConfigure = nodeType.prototype.onConfigure;
		nodeType.prototype.onConfigure = function () {
			originalConfigure?.apply(this, arguments);
			migratePreset(this);
		};
	},
});
