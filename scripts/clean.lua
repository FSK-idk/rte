local targets = { "./bin", "./build", "./.cache" }

print("[clean] Cleaning builds...")

for _, dir in ipairs(targets) do
    local exists, _, code = os.rename(dir, dir)
    if exists or code == 13 then
        local success = os.execute("rm -rf " .. dir)
        if success then
            print("[clean] OK: " .. dir)
        else
            print("[clean] ERROR: " .. dir)
        end
    else
        print("[clean] SKIP: " .. dir)
    end
end

print("[clean] Done")