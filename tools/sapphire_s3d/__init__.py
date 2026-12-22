import bpy

from .exporter import ExportSapphireS3D, menu_export


bl_info = {
	"name": "Sapphire S3D Exporter",
	"author": "Sapphire",
	"version": (1, 0, 0),
	"blender": (5, 2, 0),
	"location": "File > Export",
	"description": "Export selected mesh and light objects to Sapphire S3D",
	"category": "Import-Export",
}


CLASSES = (ExportSapphireS3D,)


class SapphireWalk(bpy.types.Operator):
	bl_idname = "view3d.sapphire_walk"
	bl_label = "Walk"
	bl_description = "Start walk navigation"

	@classmethod
	def poll(cls, context):
		return context.area is not None and context.area.type == "VIEW_3D"

	def invoke(self, context, event):
		region = next((r for r in context.area.regions if r.type == "WINDOW"), None)
		if region is None:
			return {"CANCELLED"}
		with context.temp_override(area=context.area, region=region):
			bpy.ops.view3d.walk("INVOKE_DEFAULT")
		return {"FINISHED"}


def draw_walk(self, context):
	column = self.layout.column()
	column.scale_y = 1.6
	column.scale_x = 1.6
	column.operator(SapphireWalk.bl_idname, text="", icon="VIEW_PAN")


def register():
	for cls in CLASSES:
		bpy.utils.register_class(cls)
	bpy.utils.register_class(SapphireWalk)
	bpy.types.TOPBAR_MT_file_export.append(menu_export)
	bpy.types.VIEW3D_PT_tools_active.append(draw_walk)


def unregister():
	bpy.types.VIEW3D_PT_tools_active.remove(draw_walk)
	bpy.types.TOPBAR_MT_file_export.remove(menu_export)
	bpy.utils.unregister_class(SapphireWalk)
	for cls in reversed(CLASSES):
		bpy.utils.unregister_class(cls)
