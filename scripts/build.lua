local preset = arg[1]
local target = arg[2]

if not preset or not target then
    print("[build] Usage: lua build.lua <preset> <target>")
    os.exit(1)
end

print("[build] Configuring preset `" .. preset .. "`...")
local config_cmd = "cmake --preset " .. preset
if not os.execute(config_cmd) then 
    print("[build] Error: Configuring failed for `" .. preset .. "`")
    os.exit(1)
end

print()

print("[build] Building target `" .. target .. "`...")
local build_cmd = "cmake --build --preset " .. preset .. " --target " .. target
if os.execute(build_cmd) then
    print("[build] Target `" .. target .. "` is ready")
else
    print("[build] Building failed for `" .. target .. "`")
    os.exit(1)
end

local copy_cmd = "cmake -E copy_if_different ./build/" .. preset .. "/compile_commands.json " .. "./build/compile_commands.json"
os.execute(copy_cmd)
