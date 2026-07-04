// Square + Hex drive toy wrench — parametric OpenSCAD source
// Open in OpenSCAD, tweak the parameters, then Render (F6) and Export as STL.
// L-shaped so it lies flat on the bed and prints with no supports.

// ---- Parameters (mm) ----
handle    = 12;   // square handle cross-section
long_arm  = 85;   // long arm length (from inside corner)
short_arm = 45;   // short arm length
hex_af    = 10;   // hex drive tip: across-flats
hex_len   = 14;   // hex drive tip: length
sq_size   = 8;    // square drive tip: side
sq_len    = 14;   // square drive tip: length
$fn = 64;

module wrench() {
    half = handle / 2;
    union() {
        // long arm (+X)
        translate([0, -half, 0]) cube([long_arm, handle, handle]);
        // short arm (+Y)
        translate([-half, 0, 0]) cube([handle, short_arm, handle]);

        // hex drive tip on long arm (points +X)
        translate([long_arm, 0, half])
            rotate([0, 90, 0])
                cylinder(h = hex_len, d = hex_af / cos(30), $fn = 6);

        // square drive tip on short arm (points +Y)
        translate([-sq_size/2, short_arm, half - sq_size/2])
            cube([sq_size, sq_len, sq_size]);
    }
}

wrench();
