using GLMakie
using LinearAlgebra
using Colors
using DelimitedFiles
using GeometryBasics

function visualize_solar_sail_system_3d(result_y, target_history, t_eval, n_mirrors=1, n_relays=1; 
                                       animation_fps=20, max_duration=30)
    """
    Interactive 3D visualization of solar sail system with streaming animation
    """
    
    # Constants
    AU = 1.496e11  # meters
    state_size = 6  # [x, y, z, vx, vy, vz]
    
    # Extract and reshape data
    n_timesteps = length(t_eval)
    n_frames = n_timesteps

    println("Shape of result_y: ", size(result_y))
    
    # Mirror positions (convert to AU)
    mirror_states = Array{eltype(result_y)}(undef, n_mirrors, state_size, n_frames)
    for i in 1:n_mirrors
        rows = (state_size*(i-1)+1):(state_size*i)
        mirror_states[i, :, :] = result_y[rows, :]
    end

    mirror_positions = mirror_states[:, 1:3, :] ./ AU  # Shape: (n_mirrors, 3, n_frames)
    
    # Relay positions

    relay_states = Array{eltype(result_y)}(undef, n_relays, state_size, n_frames)
    for i in 1:n_relays
        rows = (state_size*(i-1)+n_mirrors*state_size+1):(n_mirrors*state_size+state_size*i)
        relay_states[i, :, :] = result_y[rows, :]
    end

    relay_start_idx = n_mirrors * state_size + 1
    relay_end_idx = relay_start_idx + n_relays * state_size - 1

    relay_positions = relay_states[:, 1:3, :] ./ AU  # Shape: (n_relays, 3, n_frames)

    target_hist = target_history
    
    # set theme
    # set_theme!(theme_dark())

    # Set up the 3D scene - FIXED: Use size instead of resolution
    fig = Figure(autosize = true)
    ax = Axis3(fig[1, 1], 
               xlabel="X Position (AU)", 
               ylabel="Y Position (AU)", 
               zlabel="Z Position (AU)",
               title="Solar Sail System - Interactive 3D View",
               aspect=:data
            )
    
    # Calculate plot limits
    all_positions = vcat(reshape(mirror_positions, :), reshape(relay_positions, :))
    pos_range = maximum(abs.(all_positions))
    margin = 0.1 * pos_range
    # limits!(-pos_range-margin, pos_range+margin, 
    #        -pos_range-margin, pos_range+margin, 
    #        -pos_range-margin, pos_range+margin)
    limits!(-1, 1,
            -1, 1, 
            -1, 1)
    
    # Colors and markers
    sun_color = :gold
    mirror_color = :blue
    relay_colors = [:red, :green, :purple, :orange, :cyan]
    trail_alpha = 0.3
    
    # Create observables for animation
    frame_obs = Observable(1)
    
    # Sun at origin
    # scatter!(ax, [0.0], [0.0], [0.0], 
    #          color=sun_color, markersize=20, 
    #          marker=:star5, label="Sun")
    
    sun_radius_AU = 0.01  # Adjust this for visual size; actual Sun radius ≈ 0.00465 AU
    sun_mesh = GeometryBasics.Sphere(Point3f(0,0,0), sun_radius_AU)

    mesh!(ax, sun_mesh;
        color=:gold,
        shading=true,
        transparency=false,
        label="Sun"
    )
    
    # Initialize arrays for dynamic elements
    mirror_plots = []
    mirror_trails = []
    relay_plots = []
    relay_trails = []
    sun_to_mirror_lines = []
    sun_to_relay_lines = []
    mirror_to_target_lines = []
    
    # Create mirror visualizations
    for i in 1:n_mirrors
        # Mirror position (observable)
        mirror_pos = @lift(Point3f(mirror_positions[i, :, $frame_obs]))
        mirror_plot = scatter!(ax, mirror_pos, 
                              color=mirror_color, markersize=15, 
                              marker=:rect, label=i==1 ? "Mirror" : nothing)
        push!(mirror_plots, mirror_plot)
        
        # Mirror trail
        trail_points = @lift begin
            frame = $frame_obs
            start_idx = max(1, frame - 1000)  # Show last 100 points
            [Point3f(mirror_positions[i, :, j]) for j in start_idx:frame]
        end
        trail = lines!(ax, trail_points, 
                      color=(mirror_color, trail_alpha), 
                      linewidth=2)
        push!(mirror_trails, trail)
        
        # Sun to mirror connection
        sun_to_mirror = @lift [Point3f(0, 0, 0), Point3f(mirror_positions[i, :, $frame_obs])]
        line = lines!(ax, sun_to_mirror, 
                     color=:orange, linewidth=2, alpha=0.7)
        push!(sun_to_mirror_lines, line)
    end
    
    # Create relay visualizations
    for j in 1:n_relays
        relay_color = relay_colors[min(j, length(relay_colors))]
        
        # Relay position
        relay_pos = @lift(Point3f(relay_positions[j, :, $frame_obs]))
        relay_plot = scatter!(ax, relay_pos, 
                             color=relay_color, markersize=12, 
                             marker=:circle, label=j==1 ? "Relay" : nothing)
        push!(relay_plots, relay_plot)
        
        # Relay trail
        trail_points = @lift begin
            frame = $frame_obs
            start_idx = max(1, frame - 100)
            [Point3f(relay_positions[j, :, k]) for k in start_idx:frame]
        end
        trail = lines!(ax, trail_points, 
                      color=(relay_color, trail_alpha), 
                      linewidth=1)
        push!(relay_trails, trail)
        
        # Sun to relay connection (thin line)
        sun_to_relay = @lift [Point3f(0, 0, 0), Point3f(relay_positions[j, :, $frame_obs])]
        line = lines!(ax, sun_to_relay, 
                     color=(:orange, 0.3), linewidth=1)
        push!(sun_to_relay_lines, line)
    end
    
    # Mirror to target relay connections
    for i in 1:n_mirrors
        target_line = @lift begin
            frame = $frame_obs
            # Get the target index for this mirror at the current frame.
            # Works for both 1-D and 2-D target_history
            frame_targets = ndims(target_history) == 1 ? target_history : target_history[frame, :]
            # Julia arrays may be 1-indexed, so double-check your format!
            target_idx = frame_targets[i]
            if target_idx == -1
                # No valid relay, so draw line to sun (origin)
                return [Point3f(mirror_positions[i, :, frame]), Point3f(0, 0, 0)]
            elseif 0 <= target_idx < n_relays
                relay_idx = target_idx + 1 # Julia is 1-based, Python and storage might be 0-based
                return [Point3f(mirror_positions[i, :, frame]), Point3f(relay_positions[relay_idx, :, frame])]
            else
                # Out of bounds or invalid, so draw nothing
                return Point3f[]
            end
        end
        line = lines!(ax, target_line,
            color=:red, linewidth=1, alpha=0.8)
        push!(mirror_to_target_lines, line)
    end

    
    # Time display
    time_text = @lift begin
        frame = $frame_obs
        time_days = t_eval[frame] / (24 * 3600)
        "Time: $(round(time_days, digits=1)) days"
    end
    Label(fig[0, 1], time_text, fontsize=16)
    
    # Animation controls - FIXED: Remove label attributes from sliders
    controls = fig[2, 1] = GridLayout()
    
    # Play/Pause button
    is_playing = Observable(false)
    play_button = Button(controls[1, 1], label = @lift($is_playing ? "Pause" : "Play"))
    
    # Speed control - FIXED: Remove label attribute
    speed_slider = Slider(controls[1, 2], range = 1:10, value = 5, 
                         tellwidth = false)
    Label(controls[1, 3], "Speed", tellwidth = false)
    
    # Frame slider - FIXED: Remove label attribute
    frame_slider = Slider(controls[1, 4], range = 1:n_frames, value = 1,
                         tellwidth = false)
    Label(controls[1, 5], "Frame", tellwidth = false)
    
    # Connect frame slider to frame observable
    on(frame_slider.value) do val
        frame_obs[] = val
    end
    
    # Animation timer
    timer_active = Observable(false)
    
    # Play/Pause functionality
    on(play_button.clicks) do _
        is_playing[] = !is_playing[]
        timer_active[] = is_playing[]
    end
    
    # Animation loop
    @async while true
        if timer_active[]
            current_frame = frame_obs[]
            speed = speed_slider.value[]
            
            # Update frame
            next_frame = current_frame + speed
            if next_frame > n_frames
                next_frame = 1  # Loop back to start
            end
            
            frame_obs[] = next_frame
            set_close_to!(frame_slider, next_frame)
            
            sleep(1.0 / animation_fps)
        else
            sleep(0.1)  # Reduce CPU usage when paused
        end
    end
    
    # Legend
    axislegend(ax, position = :lt)

    colsize!(fig.layout, 1, Relative(0.85))      # Axis gets all the width
    rowsize!(fig.layout, 1, Relative(0.85))     # Top row: 85% of height (axis)
    rowsize!(fig.layout, 2, Relative(0.15))     # Second row: 15% (controls)
    
    return fig, frame_obs
end

# Helper function to load Python results in Julia
function load_python_results(result_y_file, target_history_file, t_eval_file)
    """
    Load results from Python simulation
    You can save these from Python using:
    
    import numpy as np
    np.save('result_y.npy', result.y)
    np.save('target_history.npy', swarm.target_history)  
    np.save('t_eval.npy', time_eval)
    """
    
    # Note: You'll need PyCall.jl to load .npy files, or save as .csv/.txt
    # For now, assuming you convert to text format:
    
    result_y = readdlm(result_y_file)
    target_history = readdlm(target_history_file, Int)
    t_eval = vec(readdlm(t_eval_file))
    
    return result_y, target_history, t_eval
end

# Load the results and create the Makie window and display the figure
result_y, target_history, t_eval = load_python_results("result_y.txt", "target_history.txt", "t_eval.txt")

fig, frame_obs = visualize_solar_sail_system_3d(result_y, target_history, t_eval, 100, 3)

display(fig)